# @file compare.py
# @brief 重みの量子化の方式 (FP32、1bit、s4k4、BTC-LLM 型の 2 値コードブック) を同じモデルで学習し、bit 数と PPL を表にする

from copy    import deepcopy
from pathlib import Path
from types   import SimpleNamespace

import argparse
import json
import re
import shutil
import torch

from model            import build_model
from model.hybrid     import QuantLinear, hybrid_lm, quant_linear
from utils.exceptions import Error
from utils.runtime    import remove_pycache
from utils.trainer    import pipeline_train

# 方式の名前の形: fp32 (量子化しない土台)、w1 (1bit)、s<n>k<K> (符号反転の組を持つ表、s4k4 など)、u<n>k<K> (組なしの表、BTC-LLM 型)。後ろに _hard で固い割り当て (無ければ柔らかい割り当て)
RUN_PATTERN = re.compile(r"(fp32|w1)|([su])(\d+)k(\d+)(_hard)?")
# 前の版の名前 (BTC-LLM 型) を新しい名前に読み替える
RUN_ALIASES = {"btc16k128": "u16k128_hard", "btc16k256": "u16k256_hard", "btc16k256_soft": "u16k256", "btc16k4096": "u16k4096_hard"}
# --runs を省いたときの方式
DEFAULT_RUNS = ("fp32", "w1", "s4k4", "s4k4_hard", "u16k128_hard", "u16k256_hard", "u16k256", "u16k4096_hard")

# QAT の学習の設定 (以前の tinylm_subbit で効いた AdamW、学習率 4e-3。重みが 0 に寄って符号が揺れないよう weight decay は 0)
QAT_STEPS         = 3000
QAT_LEARNING_RATE = 0.004
QAT_WARMUP        = 100
# 結果の表を書くファイル (log_dir の下)
TABLE_NAME = "summary.md"
# 実行ごとに消す重いファイル (fp32 の best.pth だけは QAT の始まりに使うので残す)
HEAVY_FILES = ("latest.pth", "train_state.pt", "best.pth")



def run_compare() -> None:
    '''
    #* コマンドラインを読み、選んだ方式を順に学習し、bit 数と PPL の表を log_dir/summary.md に書く。
    #? tool/quant/__main__.py から呼ぶ。学習は utils/trainer の pipeline_train() をそのまま使う。
    #! fp32 を先に学習し、その best.pth から各方式の QAT を始める。fp32 を飛ばすときは --base で best.pth を渡す。
    #! ディスクを使いすぎないよう、各実行の後に重みと学習の状態のファイルを消す (--keep で残す)。fp32 の best.pth は残す。
    #! 結果は log_dir/results.json に足していく (同じ名前、seed、タグの実行は上書き)。表はそこにある全部の実行から作り、seed で平均する。
    '''
    
    # 引数を読む
    parser = argparse.ArgumentParser(description="Compare weight quantizers (FP32, W1, s4k4, BTC-LLM binary codebooks) on one small model.")
    parser.add_argument("--config"     , type=Path , required=True)
    parser.add_argument("--runs"       , nargs="+" , default=list(DEFAULT_RUNS), help="fp32, w1, s<n>k<K>[_hard], u<n>k<K>[_hard]")
    parser.add_argument("--base"       , type=Path , default=None             , help="best.pth of the FP32 run, to skip training it")
    parser.add_argument("--seeds"      , type=int  , nargs="+", default=[0]   , help="run every quantizer once with each seed")
    parser.add_argument("--qat_steps"  , type=int  , default=QAT_STEPS        , help="steps of each QAT run")
    parser.add_argument("--lr"         , type=float, default=QAT_LEARNING_RATE, help="learning rate of the QAT (AdamW)")
    parser.add_argument("--act"        , choices=["none", "int8", "fp4", "nvfp4"], default="none", help="activation quantization of every QAT run")
    parser.add_argument("--soft_share" , type=float, default=hybrid_lm.SOFT_SHARE      , help="share of the QAT steps with soft assignment")
    parser.add_argument("--soft_start" , type=float, default=hybrid_lm.SOFT_START      , help="first temperature of the soft assignment")
    parser.add_argument("--cb_momentum", type=float, default=quant_linear.MOMENTUM  , help="decay of the moving average that moves the codebook (1.0 keeps it fixed)")
    parser.add_argument("--init_iters" , type=int  , default=quant_linear.INIT_ITERS, help="k-means steps that fit the codebook to the weights at the first step")
    parser.add_argument("--tag"        , default="", help="text added to the name of each run in results.json (to tell settings apart)")
    parser.add_argument("--keep"       , action="store_true"                  , help="keep the weights of every run")
    args   = parser.parse_args()
    
    # 方式の名前を読む (前の版の名前は読み替える)
    names = [RUN_ALIASES.get(name, name) for name in args.runs]
    wrong = [name for name in names if not RUN_PATTERN.fullmatch(name)]
    if wrong or args.qat_steps < 3 or args.lr <= 0 or not 0 <= args.soft_share <= 1 or args.soft_start <= hybrid_lm.SOFT_END or not 0 <= args.cb_momentum <= 1 or args.init_iters < 0:
        raise Error("Invalid runs or QAT settings.", detail=f"--runs: {' '.join(wrong) or '-'}, --qat_steps: {args.qat_steps}, --lr: {args.lr}", hint=f"Use fp32, w1, s<n>k<K> or u<n>k<K> (add _hard for hard assignment), --qat_steps 3 or more, --lr above 0, --soft_share from 0 to 1, --soft_start above {hybrid_lm.SOFT_END}, --cb_momentum from 0 to 1, and --init_iters 0 or more.", code=46)
    
    # 柔らかい割り当ての温度の下げ方と、表の動かし方を変える (hybrid_lm と quant_linear の定数を、この実行の間だけ書き換える)
    hybrid_lm.SOFT_SHARE    = args.soft_share
    hybrid_lm.SOFT_START    = args.soft_start
    quant_linear.MOMENTUM   = args.cb_momentum
    quant_linear.INIT_ITERS = args.init_iters
    
    # 設定を読む (main.py と同じく、文字列の外の // から行末まではコメント)
    try:
        text   = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*', lambda match: match.group(1) or "", args.config.read_text(encoding="utf-8"))
        config = json.loads(text, object_hook=lambda data: SimpleNamespace(**data))
    except (OSError, json.JSONDecodeError) as error:
        raise Error("Failed to load the config file.", detail=f"{args.config}: {error}", hint="Check the path and the JSON format.", code=1)
    if "fp32" not in names and args.base is None:
        raise Error("No FP32 weights to start the QAT from.", detail=f"--runs: {' '.join(names)}", hint="Add fp32 to --runs, or pass --base with the best.pth of an FP32 run.", code=45)
    root    = Path(config.run.log_dir)
    base    = args.base
    stored  = root / "results.json"
    results = json.loads(stored.read_text(encoding="utf-8")) if stored.exists() else {}
    
    # 方式と seed ごとに学習する (fp32 が先で、seed は最初のものだけ。QAT は fp32 の重みから、AdamW と QAT の長さで)
    jobs = [("fp32", args.seeds[0])] if "fp32" in names else []
    jobs = jobs + [(name, seed) for name in names if name != "fp32" for seed in args.seeds]
    for name, seed in jobs:
        # 名前から model.spec.quant を作る
        match                = RUN_PATTERN.fullmatch(name)
        assert match is not None
        fixed, kind, block, words, hard = match.groups()
        quant                = {"method": "none" if fixed == "fp32" else "w1", "block": 4, "words": 4, "signed": True, "soft": False} if fixed else {"method": "codebook", "block": int(block), "words": int(words), "signed": kind == "s", "soft": hard is None}
        act                  = "none" if name == "fp32" else args.act
        quant["act"]         = act
        key                  = name + (f"-A{act}" if act != "none" else "") + f"-seed{seed}" + (f"-{args.tag}" if args.tag else "")
        run                  = deepcopy(config)
        run.run.seed         = seed
        run.run.log_dir      = str(root / key)
        run.model.spec.quant = SimpleNamespace(**quant)
        if name != "fp32":
            run.model.checkpoint              = str(base)
            run.train.steps                   = args.qat_steps
            run.train.eval_interval           = max(args.qat_steps // 3, 1)
            run.train.optimizer.name          = "adamw"
            run.train.optimizer.learning_rate = args.lr
            run.train.optimizer.weight_decay  = 0.0
            run.train.scheduler.warmup_steps  = min(QAT_WARMUP, args.qat_steps // 10)
        before = set((root / key).glob("*")) if (root / key).exists() else set()
        pipeline_train(run)
        log_dir = max(set((root / key).glob("*")) - before, key=lambda path: path.stat().st_mtime)
        
        # bit 数を数える (量子化する線形層ごとに、重み、番号、表、スケールの bit を足す)
        model  = build_model(run.model.name, str(log_dir / "best.pth"), run.model.spec)
        totals = {"weights": 0.0, "index": 0.0, "codebook": 0.0, "scale": 0.0}
        for module in model.modules():
            if isinstance(module, QuantLinear):
                for part, value in module.quant_bits().items():
                    totals[part] += value
        test    = json.loads((log_dir / "test.json").read_text(encoding="utf-8"))
        history = json.loads((log_dir / "result.json").read_text(encoding="utf-8"))
        results[key] = {"name": name, "seed": seed, "tag": args.tag, "qat_steps": args.qat_steps, "lr": args.lr, "soft_share": args.soft_share, "soft_start": args.soft_start, "cb_momentum": args.cb_momentum, "init_iters": args.init_iters, **quant, **totals, "test_ppl": test["test_ppl"], "best_val_ppl": min(record["val_ppl"] for record in history), "log_dir": log_dir.as_posix()}
        stored.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        
        # 重いファイルを消す (fp32 の best.pth は QAT の始まりなので残す)
        if name == "fp32":
            base = root / "fp32_best.pth"
            shutil.copyfile(log_dir / "best.pth", base)
        if not args.keep:
            for file in HEAVY_FILES:
                (log_dir / file).unlink(missing_ok=True)
        del model
        torch.cuda.empty_cache()
    
    # 表を書く (results.json の全部の実行を、名前とタグごとに seed で平均する。bit/重みは量子化する線形層の重みの数で割る。KB はそれらの層を保存する量で、毎トークン読む重みの量でもある)
    groups: dict[str, list[dict]] = {}
    for result in results.values():
        label = result["name"] + (f" A-{result['act']}" if result.get("act", "none") != "none" else "") + (f" ({result['tag']})" if result["tag"] else "")
        groups.setdefault(label, []).append(result)
    lines = ["| 方式 | 番号 bit/重み | 全 bit/重み (表・スケール込み) | 表の割合 | 線形層の保存 KB | seed 数 | test PPL (平均) | test PPL (最小〜最大) | 最良 val PPL (平均) |", "|---|---|---|---|---|---|---|---|---|"]
    for label, group in sorted(groups.items(), key=lambda item: sum(result["test_ppl"] for result in item[1]) / len(item[1])):
        first   = group[0]
        weights = first["weights"]
        total   = first["index"] + first["codebook"] + first["scale"]
        tests   = [result["test_ppl"] for result in group]
        vals    = [result["best_val_ppl"] for result in group]
        lines.append(f"| {label} | {first['index'] / weights:.4f} | {total / weights:.4f} | {first['codebook'] / max(total, 1):.1%} | {total / 8 / 1024:.1f} | {len(group)} | {sum(tests) / len(tests):.2f} | {min(tests):.2f}〜{max(tests):.2f} | {sum(vals) / len(vals):.2f} |")
    (root / TABLE_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    remove_pycache()
    return None

