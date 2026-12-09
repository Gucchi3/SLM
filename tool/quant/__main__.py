# @file __main__.py
# @brief 重みの量子化の方式を比べる (python -m tool.quant --config config/quant_compare.json)

from .compare import run_compare



def main() -> None:
    '''
    #* 量子化の方式の比較を実行する。
    '''
    
    run_compare()
    return None


if __name__ == "__main__":
    main()
