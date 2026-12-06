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
from model.hybrid     import QuantLinear
from utils.exceptions import Error
from utils.runtime    import remove_pycache
from utils.trainer    import pipeline_train

# 比べる方式: 名前ごとの (表示名, model.spec.quant)。fp32 は量子化しない土台で、ほかはその重みから QAT で始める
RUNS: dict[str, tuple[str, dict[str, str | int | bool]]] = {
    "fp32"          : ("FP32"                        , {"method": "none"    , "block": 4 , "words": 4   , "signed": True , "soft": False}),
    "w1"            : ("W1 (1bit)"                   , {"method": "w1"      , "block": 4 , "words": 4   , "signed": True , "soft": False}),
    "s4k4"          : ("s4k4 (柔らかい割り当て)"     , {"method": "codebook", "block": 4 , "words": 4   , "signed": True , "soft": True }),
    "s4k4_hard"     : ("s4k4 (固い割り当て)"         , {"method": "codebook", "block": 4 , "words": 4   , "signed": True , "soft": False}),
    "s2k2"          : ("s2k2 (柔らかい割り当て)"     , {"method": "codebook", "block": 2 , "words": 2   , "signed": True , "soft": True }),
    "s8k8"          : ("s8k8 (柔らかい割り当て)"     , {"method": "codebook", "block": 8 , "words": 8   , "signed": True , "soft": True }),
    "s8k16"         : ("s8k16 (柔らかい割り当て)"    , {"method": "codebook", "block": 8 , "words": 16  , "signed": True , "soft": True }),
    "btc16k128"     : ("BTC n=16, K=128"             , {"method": "codebook", "block": 16, "words": 128 , "signed": False, "soft": False}),
    "btc16k256"     : ("BTC n=16, K=256"             , {"method": "codebook", "block": 16, "words": 256 , "signed": False, "soft": False}),
    "btc16k256_soft": ("BTC n=16, K=256 (柔らかい)"  , {"method": "codebook", "block": 16, "words": 256 , "signed": False, "soft": True }),
    "btc16k4096"    : ("BTC n=16, K=4096"            , {"method": "codebook", "block": 16, "words": 4096, "signed": False, "soft": False}),
}

# QAT の学習の設定 (以前の tinylm_subbit で効いた AdamW、学習率 4e-3。重みが 0 に寄って符号が揺れないよう weight decay は 0)
QAT_STEPS     = 3000
QAT_OPTIMIZER = {"name": "adamw", "learning_rate": 0.004, "weight_decay": 0.0}
QAT_WARMUP    = 100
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
    '''
    
    # 引数を読む
    parser = argparse.ArgumentParser(description="Compare weight quantizers (FP32, W1, s4k4, BTC-LLM binary codebooks) on one small model.")
    parser.add_argument("--config", type=Path, required=True                                                      )
    parser.add_argument("--runs"  , nargs="+", choices=list(RUNS), default=list(RUNS)                              )
    parser.add_argument("--base"  , type=Path, default=None, help="best.pth of the FP32 run, to skip training it")
    parser.add_argument("--keep"  , action="store_true"    , help="keep the weights of every run"                 )
    args   = parser.parse_args()
    
    # 設定を読む (main.py と同じく、文字列の外の // から行末まではコメント)
    try:
        text   = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*', lambda match: match.group(1) or "", args.config.read_text(encoding="utf-8"))
        config = json.loads(text, object_hook=lambda data: SimpleNamespace(**data))
    except (OSError, json.JSONDecodeError) as error:
        raise Error("Failed to load the config file.", detail=f"{args.config}: {error}", hint="Check the path and the JSON format.", code=1)
    if "fp32" not in args.runs and args.base is None:
        raise Error("No FP32 weights to start the QAT from.", detail=f"--runs: {' '.join(args.runs)}", hint="Add fp32 to --runs, or pass --base with the best.pth of an FP32 run.", code=45)
    root = Path(config.run.log_dir)
    base = args.base
    
    # 方式ごとに学習する (fp32 が先。QAT は fp32 の重みから、QAT の最適化器と長さで)
    results = {}
    for name in sorted(args.runs, key=lambda run: run != "fp32"):
        label, quant         = RUNS[name]
        run                  = deepcopy(config)
        run.run.log_dir      = str(root / name)
        run.model.spec.quant = SimpleNamespace(**quant)
        if name != "fp32":
            run.model.checkpoint              = str(base)
            run.train.steps                   = QAT_STEPS
            run.train.eval_interval           = QAT_STEPS // 3
            run.train.optimizer.name          = QAT_OPTIMIZER["name"]
            run.train.optimizer.learning_rate = QAT_OPTIMIZER["learning_rate"]
            run.train.optimizer.weight_decay  = QAT_OPTIMIZER["weight_decay"]
            run.train.scheduler.warmup_steps  = QAT_WARMUP
        before = set((root / name).glob("*")) if (root / name).exists() else set()
        pipeline_train(run)
        log_dir = max(set((root / name).glob("*")) - before, key=lambda path: path.stat().st_mtime)
        
        # bit 数を数える (量子化する線形層ごとに、重み、番号、表、スケールの bit を足す)
        model  = build_model(run.model.name, str(log_dir / "best.pth"), run.model.spec)
        totals = {"weights": 0.0, "index": 0.0, "codebook": 0.0, "scale": 0.0}
        for module in model.modules():
            if isinstance(module, QuantLinear):
                for key, value in module.quant_bits().items():
                    totals[key] += value
        test    = json.loads((log_dir / "test.json").read_text(encoding="utf-8"))
        history = json.loads((log_dir / "result.json").read_text(encoding="utf-8"))
        results[name] = {"label": label, **quant, **totals, "test_ppl": test["test_ppl"], "best_val_ppl": min(record["val_ppl"] for record in history), "log_dir": log_dir.as_posix()}
        (root / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        
        # 重いファイルを消す (fp32 の best.pth は QAT の始まりなので残す)
        if name == "fp32":
            base = root / "fp32_best.pth"
            shutil.copyfile(log_dir / "best.pth", base)
        if not args.keep:
            for file in HEAVY_FILES:
                (log_dir / file).unlink(missing_ok=True)
        del model
        torch.cuda.empty_cache()
    
    # 表を書く (bit/重みは、量子化する線形層の重みの数で割る。KB はそれらの層を保存するのに要る量で、毎トークン読む重みの量でもある)
    lines = ["| 方式 | n | K | 番号 bit/重み | 全 bit/重み (表・スケール込み) | 表の割合 | 線形層の保存 KB | test PPL | 最良 val PPL |", "|---|---|---|---|---|---|---|---|---|"]
    for name, result in results.items():
        weights = result["weights"]
        total   = result["index"] + result["codebook"] + result["scale"]
        coded   = result["method"] == "codebook"
        lines.append(f"| {result['label']} | {result['block'] if coded else '-'} | {result['words'] if coded else '-'} | {result['index'] / weights:.4f} | {total / weights:.4f} | {result['codebook'] / max(total, 1):.1%} | {total / 8 / 1024:.1f} | "
                     f"{result['test_ppl']:.2f} | {result['best_val_ppl']:.2f} |")
    (root / TABLE_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    remove_pycache()
    return None

