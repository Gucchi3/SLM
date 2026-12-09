# @file quant_linear.py
# @brief 重みを 1bit か 2 値コードブック (サブ 1bit) に偽量子化する線形層

from torch    import nn
from torch.nn import functional as F

import math
import torch

from .types import QuantSpec

# スケールの最小値 (0 で割らないため)
SCALE_MIN = 1e-8
# 行ごとのスケール 1 つの bit 数 (FP16 で持つとして数える)
SCALE_BITS = 16
# 表を動かす平均の減衰率 (以前の tinylm_subbit と同じ)。1.0 なら表は最初のまま動かない
MOMENTUM = 0.9
# 最初の学習ステップで表を重みに合わせる k-means の回数 (0 なら多いパターンの上位のまま。BTC-LLM は収束まで回す)
INIT_ITERS = 0
# FP4 (E2M1) で表せる大きさと、活性化の FP4 のブロックの大きさ、uint6 のブロックスケールの最大値
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_BLOCK  = 16
UINT6_MAX  = 63
# NVFP4 のブロックスケール (UE4M3) の最大値と、正規化数の最小の指数、仮数の bit 数
E4M3_MAX      = 448.0
E4M3_MIN_EXP  = -6
E4M3_MANTISSA = 3
# 活性化のテンソルのスケールを追う移動平均の減衰率 (quaver の RangeScaler の標準と同じ)
ACT_MOMENTUM = 0.95



class QuantLinear(nn.Linear):
    '''
    #* バイアスなしの線形層で、重みを spec.quant の方式で偽量子化してから掛ける。
    #? HybridBlock (hybrid_block.py) が、ブロックの線形層 (qkv、proj、fc、out、kv_up、gate) に使う。埋め込みと出力層は量子化しない。
    #? none: 量子化しない。w1: 符号 (±1) x 行ごとのスケール。codebook: 行を block 個ずつに区切り、各まとまりの符号を words 語の ±1 の表から番号で選ぶ (x 行ごとのスケール)。
    #? signed が true の codebook は、words / 2 個のパターンとその符号反転を選べる (s4k4 は block 4、words 4、signed)。false は words 個のパターンから選ぶだけ (BTC-LLM の 2 値コードブック)。
    #? 表は層ごとに持つ。最初の学習ステップで重みに多いパターンから始め、学習ステップごとに、選んだまとまりの平均の符号へ動かす (符号の k-means、BTC-LLM の多数決と同じ)。
    #? temperature が 0 より大きい学習ステップでは、各まとまりを全パターン (signed なら符号反転も) の softmax の重みで混ぜる (DKM 型の柔らかい割り当て)。0 なら固い割り当てに STE で勾配を通す。
    #? spec.act で入力 (活性化) も偽量子化できる (int8、16 個ずつの FP4 + uint6 のブロックスケール (VS-Quant 型、tn4k-subbit-accel と同じ)、または NVFP4 = FP4 + UE4M3 のブロックスケール)。
    #? fp4 と nvfp4 のブロックスケールの上には、テンソルで 1 つの静的なスケールを置く (学習中の |x| の最大の移動平均。quaver の BlockScaler + RangeScaler と同じ形)。
    #! 偽量子化なので、計算は浮動小数点のまま。重みのスケールは行ごとに 1 つで、最小二乗の値 (符号 x 重みの平均) を使う。
    #! 毎ステップ表を動かし、Python の値で分岐するので、train.compile と train.cuda_graph は false にする。
    '''
    
    words    : torch.Tensor
    sums     : torch.Tensor
    fp4      : torch.Tensor
    fp4_mid  : torch.Tensor
    act_range: torch.Tensor
    
    def __init__(self, in_features: int, out_features: int, spec: QuantSpec, seed: int) -> None:
        '''
        #* 重みと、codebook なら表 (seed で決まるランダムな ±1 のパターン) を作る。
        #! codebook では in_features を block で割り切れるようにする。
        '''
        
        # 重み (初期値は HybridBlock が標準偏差 0.02 の正規分布で入れ直す)
        super().__init__(in_features, out_features, bias=False)
        self.spec        = spec
        self.temperature = 0.0
        self.prepared    = False
        
        # 表: signed なら words / 2 個のパターン (符号反転と合わせて words 通り)。合計 sums は動く平均の元。codebook でなければ空にし、チェックポイントにも入れない (FP32 の重みから QAT を始められるように)
        count     = (spec.words // 2 if spec.signed else spec.words) if spec.method == "codebook" else 0
        generator = torch.Generator().manual_seed(seed)
        words     = torch.randint(0, 2, (count, spec.block if count else 0), generator=generator).float() * 2 - 1
        self.register_buffer("words", words       , persistent=count > 0)
        self.register_buffer("sums" , words * 1e-3, persistent=count > 0)
        
        # 活性化の FP4 の値と、丸めの境目 (隣どうしの値の真ん中)
        values = torch.tensor(FP4_VALUES)
        self.register_buffer("fp4"    , values                       , persistent=False)
        self.register_buffer("fp4_mid", (values[1:] + values[:-1]) / 2, persistent=False)
        
        # 活性化のテンソルのスケールのもとになる |x| の最大 (まだ測っていなければ NaN)。fp4 と nvfp4 のときだけチェックポイントに入れる
        self.register_buffer("act_range", torch.tensor(torch.nan), persistent=spec.act in ("fp4", "nvfp4"))
        return None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        #* x W^T を、量子化した重みで返す (none ではそのままの重み)。
        '''
        
        # 活性化 (入力) の偽量子化、勾配は STE。int8: トークンごとの動的なスケール。fp4 と nvfp4: 16 個ずつのブロックの FP4 で、ブロックのスケールは uint6 か UE4M3、その上にテンソルで 1 つの静的なスケール
        act = self.spec.act
        if act == "int8":
            step = x.detach().abs().amax(dim=-1, keepdim=True).float().clamp_min(SCALE_MIN) / 127
            x    = x + ((x.detach().float() / step).round().clamp(-127, 127) * step - x.detach()).to(x.dtype)
        elif act in ("fp4", "nvfp4"):
            # テンソルのスケール: 学習中は |x| の最大の移動平均を追い、評価ではそれを使い続ける (quaver の RangeScaler と同じ静的なスケール)
            if self.training and torch.is_grad_enabled():
                with torch.no_grad():
                    current = x.detach().abs().amax().float()
                    self.act_range.copy_(torch.where(torch.isnan(self.act_range), current, ACT_MOMENTUM * self.act_range + (1 - ACT_MOMENTUM) * current))
            
            # ブロックのスケール: |ブロック| の最大 / 6 / テンソルのスケールを、uint6 (1〜63 の整数) か UE4M3 (1/512〜448、仮数 3bit) に丸める (偶数への丸め、quaver の compute_block() と同じ)
            top    = UINT6_MAX if act == "fp4" else E4M3_MAX
            tensor = (self.act_range / (top * FP4_VALUES[-1])).clamp_min(SCALE_MIN)
            blocks = x.detach().float().unflatten(-1, (-1, FP4_BLOCK))
            ratio  = blocks.abs().amax(dim=-1, keepdim=True) / FP4_VALUES[-1] / tensor
            if act == "fp4":
                code = ratio.round().clamp(1, UINT6_MAX)
            else:
                step = 2.0 ** (torch.floor(torch.log2(ratio.clamp_min(SCALE_MIN))).clamp_min(E4M3_MIN_EXP) - E4M3_MANTISSA)
                code = ((ratio / step).round() * step).clamp(2.0 ** (E4M3_MIN_EXP - E4M3_MANTISSA), E4M3_MAX)
            scale = code * tensor
            
            # 各値を FP4 (E2M1) のいちばん近い値に丸める (6 を超える値は 6 で切る)
            level = self.fp4[torch.bucketize((blocks / scale).abs().clamp_max(FP4_VALUES[-1]), self.fp4_mid)]
            x     = x + ((blocks.sign() * level * scale).flatten(-2) - x.detach()).to(x.dtype)
        
        # 量子化しないとき
        method = self.spec.method
        weight = self.weight
        if method == "none":
            return F.linear(x, weight)
        
        # 1bit: 符号 x 行ごとのスケール (最小二乗)、勾配は STE
        rows = weight.detach().float()
        if method == "w1":
            signs = torch.where(rows >= 0, 1.0, -1.0)
            hard  = signs * (signs * rows).mean(dim=1, keepdim=True).clamp_min(SCALE_MIN)
            return F.linear(x, (weight + (hard - weight).detach()).to(x.dtype))
        
        # codebook: 最初の学習ステップで、表を重みに多いパターンから始め、INIT_ITERS 回の k-means で合わせる (読み込んだ表があれば読み込んだまま)
        stepping = self.training and torch.is_grad_enabled()
        block    = self.spec.block
        blocks   = rows.view(-1, block)
        if stepping and not self.prepared:
            with torch.no_grad():
                signs            = torch.where(blocks >= 0, 1.0, -1.0)
                signs            = signs * signs[:, :1] if self.spec.signed else signs
                patterns, counts = torch.unique(signs, dim=0, return_counts=True)
                common           = patterns[counts.argsort(descending=True)][: self.words.shape[0]]
                self.words[: len(common)] = common
                
                # INIT_ITERS 回の k-means で表を重みに合わせる (割り当てと、選ばれたまとまりの平均の符号をくり返す。選ばれなかったパターンはそのまま)
                normal = (rows / rows.abs().mean(dim=1, keepdim=True).clamp_min(SCALE_MIN)).view(-1, block)
                for _ in range(INIT_ITERS):
                    scores = blocks @ self.words.T
                    index  = scores.abs().argmax(dim=1) if self.spec.signed else scores.argmax(dim=1)
                    turn   = torch.where(scores.gather(1, index[:, None]) >= 0, 1.0, -1.0) if self.spec.signed else torch.ones(len(index), 1, device=rows.device)
                    picked = torch.zeros_like(self.sums).index_add_(0, index, turn * normal)
                    used   = torch.bincount(index, minlength=len(self.words))[:, None] > 0
                    self.words.copy_(torch.where(used, torch.where(picked >= 0, 1.0, -1.0), self.words))
                self.sums.copy_(self.words * 1e-3)
            self.prepared = True
        
        # 各まとまりが選ぶパターンと、その符号 (signed は |内積| が最大のパターンを内積の符号で、unsigned は内積が最大のパターンを +1 で使う)
        scores = blocks @ self.words.T
        if self.spec.signed:
            index = scores.abs().argmax(dim=1)
            turn  = torch.where(scores.gather(1, index[:, None]) >= 0, 1.0, -1.0)
        else:
            index = scores.argmax(dim=1)
            turn  = torch.ones(len(index), 1, device=rows.device)
        signs = (turn * self.words[index]).view_as(rows)
        scale = (signs * rows).mean(dim=1, keepdim=True).clamp_min(SCALE_MIN)
        
        # 学習ステップでは、表を選ばれたまとまりの平均の符号へ動かす (各行を |w| の平均で割り、どの行も同じ重さで数える)
        if stepping:
            with torch.no_grad():
                normal = (rows / rows.abs().mean(dim=1, keepdim=True).clamp_min(SCALE_MIN)).view(-1, block)
                picked = torch.zeros_like(self.sums).index_add_(0, index, turn * normal)
                self.sums.mul_(MOMENTUM).add_((1 - MOMENTUM) * picked)
                self.words.copy_(torch.where(self.sums >= 0, 1.0, -1.0))
        
        # 固い割り当て (評価と、温度 0 の学習ステップ): STE で勾配を通す
        if not (stepping and self.temperature > 0):
            hard = scale * signs
            return F.linear(x, (weight + (hard - weight).detach()).to(x.dtype))
        
        # 柔らかい割り当て: 内積をまとまりの大きさ (block x 行の |w| の平均) と温度で割った softmax で、全パターン (signed なら符号反転も) を混ぜる
        live    = weight.float().view(-1, block)
        size    = (block * rows.abs().mean(dim=1).clamp_min(SCALE_MIN)).repeat_interleave(rows.shape[1] // block)
        words   = torch.cat([self.words, -self.words]) if self.spec.signed else self.words
        mix     = torch.softmax(live @ words.T / size[:, None] / self.temperature, dim=1)
        mixed   = (mix @ words).view_as(rows)
        return F.linear(x, (scale * mixed).to(x.dtype))
    
    def quant_bits(self) -> dict[str, float]:
        '''
        #* この層を保存するのに要る bit 数を、重み (番号か符号)、表、スケールに分けて返す。
        #? tool/quant の比較が、層ごとに足して bit/重み を求める。
        #! none は 16bit (FP16) の重みとして数える。表は 1 層に 1 つ (block x パターン数 bit)。スケールは行ごとに SCALE_BITS bit。
        '''
        
        out_features, in_features = self.weight.shape
        count                     = out_features * in_features
        if self.spec.method == "none":
            return {"weights": count, "index": 16.0 * count, "codebook": 0.0, "scale": 0.0}
        if self.spec.method == "w1":
            return {"weights": count, "index": float(count), "codebook": 0.0, "scale": float(SCALE_BITS * out_features)}
        return {"weights": count, "index": count / self.spec.block * math.log2(self.spec.words), "codebook": float(self.words.numel()), "scale": float(SCALE_BITS * out_features)}
    
    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args, **kwargs) -> None:
        '''
        #* 重みと表を読み込み、表を読み込んだときは、重みに多いパターンからやり直さないようにする。
        '''
        
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self.prepared = self.prepared or prefix + "words" in state_dict
        return None
