import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import math
from utils import read_json
from functools import partial
from models.swin_transformer import SwinTransformer, interpolate_relative_pos_embed
from models.vit import VisionTransformer, interpolate_pos_embed
from models.bert import BertModel, BertConfig
from models.resnet import resnet50, resnet101
from torchvision.models import vgg16, vgg19_bn
from torchvision import models
from torch.autograd import Variable
# Register ruamel.yaml ScalarFloat as a safe global for torch.load(..., weights_only=True)
# This avoids UnpicklingError: Unsupported global: GLOBAL ruamel.yaml.scalarfloat.ScalarFloat
try:
    import ruamel.yaml.scalarfloat as _ruamel_scalarfloat
    try:
        # add_safe_globals is available on torch.serialization
        torch.serialization.add_safe_globals([_ruamel_scalarfloat.ScalarFloat])
    except Exception:
        # Older PyTorch versions or restricted environments may not expose add_safe_globals
        pass
except Exception:
    # ruamel may not be installed in the environment; the callers that need it will raise later
    pass
try:
    import ruamel.yaml.anchor as _ruamel_anchor
    try:
        torch.serialization.add_safe_globals([_ruamel_anchor.Anchor])
    except Exception:
        pass
except Exception:
    pass

class AllGather(torch.autograd.Function):
    """An autograd function that performs allgather on a tensor."""

    @staticmethod
    def forward(ctx, tensor, rank, world_size):
        output = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(output, tensor)
        ctx.rank = rank
        ctx.batch_size = tensor.shape[0]
        return torch.cat(output, 0)

    @staticmethod
    def backward(ctx, grad_output):
        return (
            grad_output[ctx.batch_size * ctx.rank: ctx.batch_size * (ctx.rank + 1)],
            None,
            None
        )

def allgather(tensor, rank, world_size):
    """简化的allgather函数，在单GPU模式下直接返回原tensor"""
    if world_size <= 1:
        return tensor
    else:
        return AllGather.apply(tensor, rank, world_size)

def build_vision_encoder(config, load_vision_params=False):
    """
    Args:
        load_params: False when building fine-tuning models
    """
    num_patches = (config['image_res'] // config['patch_size']) **2
    if config['use_swin']:
        vision_config = read_json(config['vision_config'])
        assert config['image_res'] == vision_config['image_res']
        
        # SwinTransformer 的实际 patch_size 在初始化时设置为 4（代码中固定）
        actual_patch_size = 4  # 从 SwinTransformer 初始化参数 patch_size=4 获得
        # 验证配置文件中的 patch_size 是否与实际一致
        assert config['patch_size'] == actual_patch_size, \
            f"配置文件中的 patch_size ({config['patch_size']}) 与 SwinTransformer 实际使用的 patch_size ({actual_patch_size}) 不匹配"
        
        vision_width = vision_config['vision_width']

        vision_encoder = SwinTransformer(img_size=vision_config['image_res'],
                                         patch_size=4,  # 实际使用的 patch_size
                                         in_chans=3,
                                         embed_dim=vision_config['embed_dim'],
                                         depths=vision_config['depths'],
                                         num_heads=vision_config['num_heads'],
                                         window_size=vision_config['window_size'],
                                         mlp_ratio=4.,
                                         qkv_bias=True,
                                         drop_rate=0.0,
                                         drop_path_rate=0.1,
                                         ape=False,
                                         patch_norm=True,
                                         use_checkpoint=False)

        if load_vision_params and vision_config['ckpt']:
            # download from https://github.com/microsoft/Swin-Transformer
            state_dict = torch.load(vision_config['ckpt'], map_location="cpu", weights_only=True)['model']

            for k in list(state_dict.keys()):
                if 'relative_position_bias_table' in k:
                    dst_num_pos = (2 * vision_config['window_size'] - 1)** 2
                    state_dict[k] = interpolate_relative_pos_embed(state_dict[k], dst_num_pos, param_name=k)
                elif ('relative_position_index' in k) or ('attn_mask' in k):
                    del state_dict[k]

    else:
        # VisionTransformer 的实际 patch_size 从配置文件读取（初始化时使用 config['patch_size']）
        actual_patch_size = config['patch_size']  # 实际使用的 patch_size
        # 验证配置文件中的 patch_size 是否符合模型要求（原代码隐含要求 16，保留此逻辑）
        assert actual_patch_size == 16, \
            f"VisionTransformer 要求 patch_size 为 16，但配置文件中为 {actual_patch_size}"
        
        vision_width = 384

        vision_encoder = VisionTransformer(
            img_size=config['image_res'], 
            patch_size=actual_patch_size,  # 使用实际 patch_size
            embed_dim=384, 
            depth=12, 
            num_heads=12,
            mlp_ratio=4, 
            qkv_bias=True, 
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            local_attn_depth=4)

        if load_vision_params:
            # download from https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth
            state_dict = torch.load("data/deit_small_patch16_224-cd65a155.pth", map_location="cpu", weights_only=True)["model"]
            pos_embed_reshaped = interpolate_pos_embed(state_dict['pos_embed'], num_patches=num_patches, num_extra_tokens=1)
            state_dict['pos_embed'] = pos_embed_reshaped


    if load_vision_params and (config['use_swin'] and vision_config['ckpt']):  # 修复此处的条件判断，避免未定义变量
        if config['use_swin']:
            print("### Load Trans-Encoder[SWin-T]: ", flush=True)
        else:
            print("### Load Trans-Encoder[ViT]: ", flush=True)
        msg = vision_encoder.load_state_dict(state_dict, strict=False)
        # print("missing_keys: ", msg.missing_keys)
        # print("unexpected_keys: ", msg.unexpected_keys)

    return vision_encoder, vision_width


def build_conv_encoder(config, load_vision_params=False, ins='resnet'):
    resnet_ckpt = config['resnet_ckpt']
    finetune_conv = False
    # # 加载resnet前n-1层
    if ins == 'resnet':
        ## resnet as ins-encoder
        resnet_with_last = nn.Sequential(*list(resnet50(num_classes=30).children())[:-1])
        # resnet_with_last = nn.Sequential(*list(resnet101(num_classes=30).children())[:-1])
        conv_width = 2048  # 特征维度大小为2048
    elif ins == 'vgg':
        ## vgg as ins-encoder
        # vgg = vgg16(num_classes=30)
        vgg = vgg19_bn(num_classes=30)
        vgg.classifier[6] = nn.Linear(4096, 2048)
        resnet_with_last = vgg
        conv_width = 2048  # 特征维度大小为2048
    else:
        raise ValueError

    if load_vision_params and resnet_ckpt:
        print("### Load Conv-Encoder[ResNet-50]: ", flush=True)
        try:
            state_dict = torch.load(resnet_ckpt, map_location="cpu", weights_only=True)
            if len(state_dict) < 10:
                state_dict = state_dict['model']
            if ins == 'vgg':
                state_dict.pop('classifier.6.weight')
                state_dict.pop('classifier.6.bias')
            resnet_with_last.load_state_dict(state_dict, strict=False)
        except Exception as e:
            print(f"Warning: Failed to load ResNet model: {e}")
            print("Using randomly initialized ResNet model")
        
        print(f"### Freezing {ins} parameters...", flush=True)
    for param in resnet_with_last.parameters():
        param.requires_grad = False  # 关掉梯度计算
        # # 更新参数
        # for child in resnet_with_last.children():
        #     for param in child.parameters():
        #         param.requires_grad = finetune_conv
    return resnet_with_last, conv_width


def build_text_encoder(config, load_text_params=False):
    # 加载text config
    text_config = read_json(config['text_config'])
    text_width = text_config['hidden_size']
    # 建立bert模型
    bert_config = BertConfig.from_json_file(config['text_config'])
    text_encoder = BertModel(bert_config)

    if load_text_params:
        # 加载预训练参数
        print("### Load Trans-Encoder[Bert-B]: ", flush=True)
        try:
            # 尝试从本地加载
            init_checkpoint = config['text_encoder'] + '/pytorch_model.bin'
            if os.path.exists(init_checkpoint):
                state_dict = torch.load(init_checkpoint, map_location='cpu', weights_only=True)
                text_encoder.load_state_dict(state_dict, strict=False)
            else:
                # 从transformers库加载
                from transformers import AutoModel
                bert_model = AutoModel.from_pretrained(config['text_encoder'])
                text_encoder.load_state_dict(bert_model.state_dict(), strict=False)
        except Exception as e:
            print(f"Warning: Failed to load BERT model: {e}")
            print("Using randomly initialized BERT model")
        
        # 更新参数
        for child in text_encoder.children():
            for param in child.parameters():
                param.requires_grad = True

    return text_encoder, text_width


def build_mlp(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim * 2),
        nn.LayerNorm(input_dim * 2),
        nn.GELU(),
        nn.Linear(input_dim * 2, output_dim))


def build_self_attention(config, model='image'):
    embed_dim = config['embed_dim']
    dropout_r = config['dropout_r']
    head = config['head']
    if model == 'cross':
        return CroSA(embed_dim, dropout_r, head)
    elif model == 'image':
        return MHSA(embed_dim, dropout_r, head)
    elif model == 'text':
        return MHSA(embed_dim, dropout_r, head)
    else:
        raise ValueError

def clones(module, N):
    """Produce N identical layers.
    """
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def load_pretrained_pgr(ckpt_rpath, config, is_eval=False, load_text=False):

    if not ckpt_rpath or ckpt_rpath == '':
        print("No checkpoint provided, skipping pretrained model loading")
        return {}
        
    # Try to load only model weights to reduce peak CPU memory usage when deserializing
    try:
        checkpoint = torch.load(ckpt_rpath, map_location='cpu', weights_only=True)
    except Exception as e:
        # If weights_only fails (UnpicklingError or unsupported globals), fall back to full load.
        # This can execute arbitrary code inside the checkpoint — only do this if you trust the
        # checkpoint source. We surface a clear warning so users can make an informed decision.
        err_str = str(e)
        print("Warning: weights_only load failed:", err_str, flush=True)
        print("Retrying torch.load without weights_only. Ensure you trust the checkpoint source.", flush=True)
        try:
            checkpoint = torch.load(ckpt_rpath, map_location='cpu')
        except Exception:
            # If this still fails, re-raise the original exception for visibility
            raise
    state_dict = checkpoint['model'] if 'model' in checkpoint.keys() else checkpoint

    num_patches = (config['image_res'] // config['patch_size']) ** 2

    print("### Loading pretrained vision encoder", flush=True)

    window_size = read_json(config['vision_config'])['window_size']

    for k in list(state_dict.keys()):
        if 'relative_position_bias_table' in k:
            dst_num_pos = (2 * window_size - 1) ** 2
            state_dict[k] = interpolate_relative_pos_embed(state_dict[k], dst_num_pos, param_name=k)
        elif ('relative_position_index' in k) or ('attn_mask' in k):
            del state_dict[k]

    if load_text:
        print("### Loading pretrained text encoder", flush=True)
        for key in list(state_dict.keys()):
            if 'text_encoder.' in key:
                if 'bert.' in key:
                    encoder_key = key.replace('bert.', '')
                    state_dict[encoder_key] = state_dict[key]
                    del state_dict[key]

    return state_dict

class CroSA(nn.Module):
    def __init__(self,embed_dim, dropout_r=0.2, head=8):
        super(CroSA, self).__init__()
        self.embed_dim = embed_dim
        self.dropout_r = dropout_r
        self.head = head
        self.mhatt_cross = MHAtt(self.embed_dim, self.dropout_r, self.head)
        self.ffn = build_mlp(self.embed_dim, self.embed_dim)
        self.dropout1 = nn.Dropout(self.dropout_r)
        self.norm1 = nn.LayerNorm(self.embed_dim)
        self.dropout2 = nn.Dropout(self.dropout_r)
        self.norm2 = nn.LayerNorm(self.embed_dim)

    def forward(self, x, y, x_mask=None, y_mask=None):
        y = self.norm1(y + self.dropout1(self.mhatt_cross(y, y, x, y_mask)))
        y = self.norm2(y + self.dropout2(self.ffn(y)))
        return y

class MHSA(nn.Module):
    def __init__(self, embed_dim, dropout_r=0.2, head=8):
        super(MHSA, self).__init__()
        self.embed_dim = embed_dim
        self.dropout_r = dropout_r
        self.head = head
        self.mhatt = MHAtt(self.embed_dim, self.dropout_r, self.head)
        self.ffn = build_mlp(self.embed_dim, self.embed_dim)
        self.dropout1 = nn.Dropout(self.dropout_r)
        self.norm1 = nn.LayerNorm(self.embed_dim)
        self.dropout2 = nn.Dropout(self.dropout_r)
        self.norm2 = nn.LayerNorm(self.embed_dim)

    def forward(self, x, x_mask=None):
        x = self.norm1(x + self.dropout1(self.mhatt(x, x, x, x_mask)))
        x = self.norm2(x + self.dropout2(self.ffn(x)))
        return x

class MHAtt(nn.Module):
    def __init__(self, embed_dim, dropout_r=0.2, head=8):
        super(MHAtt, self).__init__()
        self.embed_dim = embed_dim
        self.dropout_r = dropout_r
        self.head = head
        self.linear_v = nn.Linear(self.embed_dim, self.embed_dim)
        self.linear_k = nn.Linear(self.embed_dim, self.embed_dim)
        self.linear_q = nn.Linear(self.embed_dim, self.embed_dim)
        self.linear_merge = nn.Linear(self.embed_dim, self.embed_dim)
        self.dropout = nn.Dropout(self.dropout_r)

    def forward(self, v, k, q, mask=None):
        # print('q: {}'.format(q.shape))
        bs = q.size(0)
        v = self.linear_v(v).view(bs, -1, self.head, self.embed_dim // self.head).transpose(1, 2)
        k = self.linear_k(k).view(bs, -1, self.head, self.embed_dim // self.head).transpose(1, 2)
        q = self.linear_q(q).view(bs, -1, self.head, self.embed_dim // self.head).transpose(1, 2)
        # print('q_linear: {}'.format(q.shape))
        atted = self.att(v, k, q, mask)
        # print('atted: {}'.format(atted.shape))
        atted = atted.transpose(1, 2).contiguous().view(bs, -1, self.embed_dim)
        atted = self.linear_merge(atted)
        return atted

    def att(self, v, k, q, mask=None):
        d_k = q.shape[-1]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)
        # print('scores: {}'.format(scores.shape))
        att_map = torch.softmax(scores, dim=-1)
        att_map = self.dropout(att_map)
        return torch.matmul(att_map, v)

class PGRBase(nn.Module):
    def __init__(self, config=None, load_vision_params=False, load_text_params=True,
                 use_contrastive_loss=False, use_affil_loss=False):
        super().__init__()
        if config['is_baseline']:
            self.vision_encoder, vision_width = build_vision_encoder(config, load_vision_params=load_vision_params)
            self.text_encoder, text_width = build_text_encoder(config, load_text_params=load_text_params)
            self.vision_width = vision_width
            self.text_width = text_width
            self.embed_dim = config['embed_dim']
            self.max_tokens = config['max_tokens']
            if config['use_triplet_loss'] == False:
                self.temp = nn.Parameter(torch.ones([]) * config['temp1'])
            if config['use_affil_loss']:
                self.temp2 = nn.Parameter(torch.ones([]) * config['temp2']) # without AFLoss
            self.vision_proj = nn.Linear(self.vision_width, self.embed_dim)
            self.text_proj = nn.Linear(self.text_width, self.embed_dim)
        else:
            self.vision_encoder, vision_width = build_vision_encoder(config, load_vision_params=load_vision_params)
            self.text_encoder, text_width = build_text_encoder(config, load_text_params=load_text_params)
            self.conv_encoder, conv_width = build_conv_encoder(config, load_vision_params=False) # without VIR
            self.vision_width = vision_width
            self.text_width = text_width
            self.conv_width = conv_width # without VIR
            self.embed_dim = config['embed_dim']
            self.max_tokens = config['max_tokens']
            self.temp = nn.Parameter(torch.ones([]) * config['temp1'])
            if config['use_affil_loss']:
                self.temp2 = nn.Parameter(torch.ones([]) * config['temp2']) # without AFLoss
            self.vision_proj = nn.Linear(self.vision_width, self.embed_dim)
            self.text_proj = nn.Linear(self.text_width, self.embed_dim)
            self.conv_proj = nn.Linear(self.conv_width, self.embed_dim)  # without VIR
            self.mapping_img = clones(nn.Linear(self.embed_dim, self.embed_dim), config['instru_num']) # without VIR
            self.mapping_txt = clones(nn.Linear(self.embed_dim, self.embed_dim), config['cycle_num']) # without LCA
            self.head_img = nn.Linear(self.embed_dim, self.embed_dim) # without VIR
            self.head_txt = nn.Linear(self.embed_dim, self.embed_dim) # without LCA
            self.img_sa = clones(build_self_attention(config, model='image'), config['instru_num']) # without VIR
            self.img_ca = clones(build_self_attention(config, model='cross'), config['instru_num']) # without VIR
            self.txt_sa = clones(build_self_attention(config, model='text'), config['cycle_num'])# without LCA
            self.txt_ca = clones(build_self_attention(config, model='cross'),config['cycle_num'])# without LCA

    def load_pretrained_pgr(self, ckpt_rpath, config, is_eval=False):
        state_dict = load_pretrained_pgr(ckpt_rpath, config, is_eval=is_eval, load_text=True)
        msg = self.load_state_dict(state_dict, strict=False)
        print('load checkpoint from %s' % ckpt_rpath)
        print("missing_keys: ", [p for p in msg.missing_keys if 'vision_encoder' not in p])
        print("unexpected_keys: ", msg.unexpected_keys)

    def get_vision_embeds(self, image):
        """
        vision_embeds: cls + patch embeds
        """
        return F.normalize(self.vision_proj(self.vision_encoder(image))[:, 0, :])

    def get_text_embeds(self, text_ids):
        """
        text_embeds: cls + sequence embeds
        """
        return F.normalize(self.text_proj(self.text_encoder(text_ids))[:, 0, :])

    # def get_vision_fusion_embeds(self, image, config):
    #     """
    #     Vision Instruction Representation-VLR
    #     """
    #     filter_size = config['filter_size']
    #     swin_feat = self.vision_proj(self.vision_encoder(image))
    #     # ResNet and VGG
    #     conv_feat = self.conv_proj(self.conv_encoder(image).squeeze()).unsqueeze(dim=1)
    #     # ## Swin and ViT
    #     # conv_feat = self.conv_proj(self.conv_encoder(image)[:, 0, :].squeeze()).unsqueeze(dim=1)

    #     image_g_emb = swin_feat[:, 0, :]
    #     swin_feat_loc = swin_feat[:, 0:50,:]

    #     # Rank & Filter
    #     score_feat = F.softmax(torch.matmul(swin_feat_loc, conv_feat.transpose(-2, -1)).squeeze(), dim=-1)
    #     sorted_fscore, sorted_ind = torch.sort(score_feat, dim=1, descending=True)
    #     swin_feat_fi_ = []
    #     for i in range(swin_feat_loc.shape[0]):
    #         swin_feat_fi_.append(torch.index_select(swin_feat_loc[i,:,:], 0, sorted_ind[i]).unsqueeze(dim=0))
    #     swin_feat_fi = torch.cat(swin_feat_fi_, dim=0)[:, :filter_size, :]
    #     conv_feats = conv_feat.expand(swin_feat_fi.shape)
    #     # print('conv_feats{}'.format(conv_feats.shape))
    #     for i in range(config['instru_num']):
    #         swin_att = self.img_sa[i](swin_feat_fi)
    #         # swin_inst = self.img_ca[i](swin_att, self.mapping_img[i](conv_feat))
    #         swin_inst = self.img_ca[i](self.mapping_img[i](conv_feats), swin_att)
    #         # print('swin_inst: {}'.format(swin_inst.shape))
    #         swin_feat_fi = swin_inst

    #     img_l_adj = swin_inst[:, 0, :]
    #     return F.normalize(image_g_emb + self.head_img(img_l_adj))
    def get_vision_fusion_embeds(self, image, config):
        """
        Symptom Attention Module-SAM
        """
        filter_size = config['filter_size']
        swin_feat = self.vision_proj(self.vision_encoder(image))  # 原始视觉特征，形状为 [batch, seq_len, embed_dim]
        # ResNet和VGG的卷积特征（禁用SAM时可能用不到，但保留）
        conv_feat = self.conv_proj(self.conv_encoder(image).squeeze()).unsqueeze(dim=1)

        image_g_emb = swin_feat[:, 0, :]  # 全局特征（[CLS]）
        swin_feat_loc = swin_feat[:, 0:50, :]  # 局部特征（前50个patch）

    # 仅当启用SAM（instru_num > 0）时才进行特征筛选，否则直接使用原始特征
        if config['instru_num'] > 0 and filter_size > 0:
        # Rank & Filter（SAM启用时的逻辑）
            score_feat = F.softmax(torch.matmul(swin_feat_loc, conv_feat.transpose(-2, -1)).squeeze(), dim=-1)
            sorted_fscore, sorted_ind = torch.sort(score_feat, dim=1, descending=True)
            swin_feat_fi_ = []
            for i in range(swin_feat_loc.shape[0]):
                swin_feat_fi_.append(torch.index_select(swin_feat_loc[i,:,:], 0, sorted_ind[i]).unsqueeze(dim=0))
            swin_feat_fi = torch.cat(swin_feat_fi_, dim=0)[:, :filter_size, :]  # 筛选特征
            conv_feats = conv_feat.expand(swin_feat_fi.shape)
        
        # SAM的交叉注意力增强
            for i in range(config['instru_num']):
                swin_att = self.img_sa[i](swin_feat_fi)
                swin_inst = self.img_ca[i](self.mapping_img[i](conv_feats), swin_att)
                swin_feat_fi = swin_inst
        else:
        # 禁用SAM时：直接使用原始局部特征，跳过筛选（避免长度为0）
            swin_inst = swin_feat_loc  # 形状为 [batch, 50, embed_dim]，第1维度不为0

    # 现在swin_inst的第1维度至少为50，索引0不会越界
        img_l_adj = swin_inst[:, 0, :]
        return F.normalize(image_g_emb + self.head_img(img_l_adj))

    def get_text_fusion_embeds(self, text_ids, config):
        """
        Symptom Recurrent Extraction--SRE
        """
        text_feat = self.text_proj(self.text_encoder(text_ids))
        # mask_text_feat = self.text_proj(self.text_encoder(mask_text_ids))
        nu_text = text_feat.shape[1]
        text_g_emb = text_feat[:, 0, :]
        text_l_embs = text_feat[:, 0:nu_text, :]

        for i in range(config['cycle_num']):
            text_att = self.txt_sa[i](text_l_embs)
            # text_cros = self.txt_ca[i](text_att, self.mapping_txt[i](text_l_embs))
            text_cros = self.txt_ca[i](self.mapping_txt[i](text_l_embs), text_att)
            text_l_embs = text_cros
        text_l_adj = text_l_embs[:, 0, :]
        return F.normalize(text_g_emb + self.head_txt(text_l_adj))

        ### 等参SA实验
        text_feat = self.text_proj(self.text_encoder(text_ids))
        nu_text = text_feat.shape[1]
        text_g_emb = text_feat[:, 0, :]
        text_l_embs = text_feat[:, 0:nu_text, :]
        for i in range(config['cycle_num']):
            text_att = self.txt_sa[i](text_l_embs)
            text_l_embs = text_att

        text_l_adj = text_l_embs[:, 0, :]
        return F.normalize(self.head_txt(text_l_adj))


    def get_contr_loss(self, image_feat, text_feat, idx=None, label=None, config=None):
        """
        Args:
            image_feat, text_feat: normalized
        Returns: contrastive loss
        """
        assert image_feat.size(-1) == self.embed_dim
        assert text_feat.size(-1) == self.embed_dim

        # 在单GPU模式下，直接使用原tensor
        try:
            image_feat_all = allgather(image_feat, torch.distributed.get_rank(), torch.distributed.get_world_size())
            text_feat_all = allgather(text_feat, torch.distributed.get_rank(), torch.distributed.get_world_size())
            idx_all = allgather(idx, torch.distributed.get_rank(), torch.distributed.get_world_size()) if idx is not None else None
        except:
            # 单GPU模式，直接使用原tensor
            image_feat_all = image_feat
            text_feat_all = text_feat
            idx_all = idx
        
        logits = image_feat_all @ text_feat_all.t() / self.temp

        # print(logits)
        bsz = image_feat_all.shape[0]

        if idx is None:
            labels = torch.arange(bsz, device=image_feat.device)
            loss_i2t = F.cross_entropy(logits, labels)
            loss_t2i = F.cross_entropy(logits.t(), labels)

        else:
            idx = idx.view(-1, 1)
            assert idx.size(0) == image_feat.size(0)

            ## 生成对角阵
            idx_all = idx_all.view(-1, 1)
            pos_idx = torch.eq(idx_all, idx_all.t()).float()
            labels = pos_idx / pos_idx.sum(dim=1, keepdim=True)

            loss_i2t = -torch.sum(F.log_softmax(logits, dim=1) * labels, dim=1).mean()
            loss_t2i = -torch.sum(F.log_softmax(logits.t(), dim=1) * labels, dim=1).mean()

        return (loss_i2t + loss_t2i) / 2

    def get_affil_loss(self, image_feat, text_feat, idx=None, label=None, config=None):

        assert image_feat.size(-1) == self.embed_dim
        assert text_feat.size(-1) == self.embed_dim

        # logits = image_feat @ text_feat.t()
        la_idx = torch.eq(label.unsqueeze(dim=1), label.unsqueeze(dim=1).t()).float()

        # 然后计算他们的聚类中心
        img_centers = []
        txt_centers = []
        for i in range(image_feat.shape[0]):
            # # 计算均值聚类中心
            mod = la_idx[i].unsqueeze(dim=1)
            mask = mod.repeat(1, 512)
            non_zero_num = torch.sum(mod, dim=0)
            # print(non_zero_num)
            img_center = (image_feat * mask).sum(dim=0, keepdim=True) / non_zero_num
            txt_center = (text_feat * mask).sum(dim=0, keepdim=True) / non_zero_num

            img_centers.append(img_center)
            txt_centers.append(txt_center)

        img_centers = torch.cat(img_centers, dim=0)
        txt_centers = torch.cat(txt_centers, dim=0)

        # 在单GPU模式下，直接使用原tensor
        try:
            img_centers_all = allgather(img_centers, torch.distributed.get_rank(), torch.distributed.get_world_size())
            txt_centers_all = allgather(txt_centers, torch.distributed.get_rank(), torch.distributed.get_world_size())
            image_feat_all = allgather(image_feat, torch.distributed.get_rank(), torch.distributed.get_world_size())
            text_feat_all = allgather(text_feat, torch.distributed.get_rank(), torch.distributed.get_world_size())
        except:
            # 单GPU模式，直接使用原tensor
            img_centers_all = img_centers
            txt_centers_all = txt_centers
            image_feat_all = image_feat
            text_feat_all = text_feat

        img2txt_center = image_feat_all @ txt_centers_all.t() / self.temp2
        txt2img_center = text_feat_all @ img_centers_all.t() / self.temp2

        bsz = img2txt_center.shape[0]
        labels = torch.eye(bsz, device=image_feat.device)

        loss_i2t = -torch.sum(F.log_softmax(img2txt_center, dim=1) * labels, dim=1).mean()
        loss_t2i = -torch.sum(F.log_softmax(txt2img_center.t(), dim=1) * labels, dim=1).mean()

        return (loss_i2t + loss_t2i) / 2

    def get_triplet_loss(self, image_feat, text_feat, margin=0.2, max_violation=False):

        assert image_feat.size(-1) == self.embed_dim
        assert text_feat.size(-1) == self.embed_dim

        # 在单GPU模式下，直接使用原tensor
        try:
            image_feat_all = allgather(image_feat, torch.distributed.get_rank(), torch.distributed.get_world_size())
            text_feat_all = allgather(text_feat, torch.distributed.get_rank(), torch.distributed.get_world_size())
        except:
            # 单GPU模式，直接使用原tensor
            image_feat_all = image_feat
            text_feat_all = text_feat
        scores = image_feat_all @ text_feat_all.t()

        # print(logits)
        bsz = image_feat_all.shape[0]


        diagonal = scores.diag().view(bsz, 1)

        d1 = diagonal.expand_as(scores)
        d2 = diagonal.t().expand_as(scores)

        # compare every diagonal score to scores in its column
        # caption retrieval
        cost_s = (margin + scores - d1).clamp(min=0)
        # compare every diagonal score to scores in its row
        # image retrieval
        cost_im = (margin + scores - d2).clamp(min=0)

        mask = torch.eye(scores.size(0)) > .5
        I = Variable(mask)
        if torch.cuda.is_available():
            I = I.cuda(device=image_feat.device)
        cost_s = cost_s.masked_fill_(I, 0)
        cost_im = cost_im.masked_fill_(I, 0)

        if max_violation:
            cost_s = cost_s.max(1)[0]
            cost_im = cost_im.max(0)[0]

        sum_cost_s = cost_s.sum()
        sum_cost_im = cost_im.sum()

        return sum_cost_s + sum_cost_im

