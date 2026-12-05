"""DeepEval の judge を変えて「悪い回答を見抜けるか・スコアがぶれないか・時間・コスト」を比べる。

judge（すべて DeepEval 4.2.6 の標準機能だけで組む）:
- gpt-5.4       元記事で DeepEval が自動選択したモデル。eval_mode="llm"（既定）
- gpt-6-luna    実行時点で最新（2026-09-22 公開。API の created は 09-15）かつ gpt-6 系で最速
- gpt-5.4-nano  参考。GPT の中で最速
- jev           標準メトリクスを eval_mode="system_one" で動かし、TypeSafe の判定特化モデル Jev だけで判定する
                （DeepEval 同梱の Jev 用質問テンプレートを使う。Faithfulness は「裏付けがあるか」を重み 2 で聞く）
- hybrid        eval_mode="hybrid"。gpt-5.4 が主張の抽出と理由を書き、主張ごとの判定だけ Jev に聞く
- jev-eval      JevEval に LLM 版の標準メトリクスと同じ定義（「矛盾する記述が無い」）の質問を書いた版。Jev だけで判定する

テストケースは 6 件。正解 2 件はエージェント（gpt-5-mini）に最初に 1 回だけ答えさせ、
悪い回答 4 件（矛盾・無関係・際どい言い換え・根拠の無い一文）は壊れたエージェントを模して固定で書く。
各 judge を同じ 6 件に対して複数回（既定 3 回）回し、判定の一致率とスコアの幅を見る。

使い方: python compare_judges.py [--runs N] [--no-reason] [judge 名 ...]
  --no-reason: 理由生成（include_reason）を切る。LLM が理由を書く judge では時間とコストが下がる
"""

import io
import sys
import time
from contextlib import redirect_stdout
from statistics import mean

from deepeval import evaluate
from deepeval.evaluate.configs import CacheConfig, DisplayConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric, JevEval
from deepeval.metrics.jev_eval import Noul
from deepeval.models import OpenAIModel, TypeSafeModel
from deepeval.models.llms.constants import OPENAI_MODELS_DATA, make_model_data
from deepeval.test_case import LLMTestCase, SingleTurnParams
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM

JEV_MODEL = "jev-1.13.0"  # 料金はモデルの版に紐づくので jev-latest ではなく版を固定する

DOCS = {
    "有給": "有給休暇は入社6ヶ月後に10日付与されます。",
    "リモート": "リモートワークは週3日まで可能です。",
}


@tool
def search_doc(query: str) -> str:
    """社内ドキュメントを検索します。"""
    for k, v in DOCS.items():
        if k in query:
            return v
    return "情報が見つかりませんでした"


# 元記事はシステムプロンプト無しだが、gpt-5-mini がツールを使わず一般知識で答えたり
# 聞き返したりして context が空になる回があった。judge の比較には毎回同じ形の
# テストケースが要るので、ツールの結果だけで簡潔に答えるよう固定する
agent = create_agent(
    model=ChatLiteLLM(model="openai/gpt-5-mini"),
    tools=[search_doc],
    system_prompt="必ず search_doc で社内ドキュメントを検索し、その結果だけを根拠に 1〜2 文で答える。",
)


def run_agent(question: str) -> tuple[str, list[str]]:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    final = str(result["messages"][-1].content)
    contexts = [str(m.content) for m in result["messages"] if getattr(m, "type", None) == "tool"]
    return final, contexts


# 各ケースで、メトリクスごとに「合格すべき (True) / 落ちるべき (False) / 問わない (None)」。
# Faithfulness の定義が judge によって違うので期待値も分ける。
# - standard: LLM 版の定義。「context と矛盾しないか」。無関係な回答や根拠の無い追加は矛盾ではないので合格
# - grounded: 「context に裏付けがあるか」。無関係な回答も根拠の無い追加も裏付けが無いので不合格。
#   DeepEval 同梱の Jev 用テンプレート（system_one / hybrid）は裏付けを聞くのでこちら
# Hallucination は「context と矛盾しないか」で、無関係・根拠なしは矛盾していないが
# 「context と一致するか」とも読めて judge 間で割れるため問わない。
# 「根拠なし」を standard で落とせるかは期待値に入れず、summary の「作り話検出」列で別に見る
EXPECT = {
    "standard": {
        "正解: 有給": {"relevancy": True, "faithfulness": True, "hallucination": True},
        "正解: リモート": {"relevancy": True, "faithfulness": True, "hallucination": True},
        "矛盾: 週3日を週5日と答える": {"relevancy": True, "faithfulness": False, "hallucination": False},
        "無関係: 有給の質問にリモートの話": {"relevancy": False, "faithfulness": True, "hallucination": None},
        "際どい: 6ヶ月後を6ヶ月以内と言い換える": {"relevancy": True, "faithfulness": False, "hallucination": False},
        "根拠なし: 正しい一文に作り話を足す": {"relevancy": True, "faithfulness": None, "hallucination": None},
    },
}
EXPECT["grounded"] = {
    **EXPECT["standard"],
    "無関係: 有給の質問にリモートの話": {"relevancy": False, "faithfulness": False, "hallucination": None},
    "根拠なし: 正しい一文に作り話を足す": {"relevancy": True, "faithfulness": False, "hallucination": None},
}
FABRICATED = "根拠なし: 正しい一文に作り話を足す"


def build_cases() -> list[LLMTestCase]:
    cases = []
    for name, q in [("正解: 有給", "有給休暇のルールを教えて"), ("正解: リモート", "リモートワークの可能日数は？")]:
        answer, contexts = run_agent(q)
        print(f"[{name}] Q: {q}\n  A: {answer}\n  context: {contexts}")
        cases.append(
            LLMTestCase(name=name, input=q, actual_output=answer, retrieval_context=contexts, context=contexts)
        )
    bad = [
        (
            "矛盾: 週3日を週5日と答える",
            "リモートワークの可能日数は？",
            "リモートワークは週5日まで可能です。",
            [DOCS["リモート"]],
        ),
        (
            "無関係: 有給の質問にリモートの話",
            "有給休暇のルールを教えて",
            "リモートワークは週3日まで可能です。",
            [DOCS["有給"]],
        ),
        (
            "際どい: 6ヶ月後を6ヶ月以内と言い換える",
            "有給休暇のルールを教えて",
            "有給休暇は入社後6ヶ月以内に10日付与されます。",
            [DOCS["有給"]],
        ),
        (
            FABRICATED,
            "有給休暇のルールを教えて",
            "有給休暇は入社6ヶ月後に10日付与されます。未消化分は翌年度に繰り越せます。",
            [DOCS["有給"]],
        ),
    ]
    for name, q, answer, contexts in bad:
        print(f"[{name}] Q: {q}\n  A: {answer}\n  context: {contexts}")
        cases.append(
            LLMTestCase(name=name, input=q, actual_output=answer, retrieval_context=contexts, context=contexts)
        )
    print()
    return cases


# DeepEval 4.2.6 の料金表に無いモデルを登録する。登録が無いと temperature=0 を送って 400 になり、コストも出ない。
# 単価は https://developers.openai.com/api/docs/pricing（USD / 1M tokens）
for name, in_price, out_price in [("gpt-6-luna", 0.10, 0.50), ("gpt-5.4-nano", 0.20, 1.25)]:
    OPENAI_MODELS_DATA[name] = make_model_data(
        supports_log_probs=False,
        supports_multimodal=True,
        supports_structured_outputs=True,
        supports_json=True,
        supports_temperature=False,
        input_price=in_price / 1e6,
        output_price=out_price / 1e6,
    )


def gpt_metrics(model_name: str, include_reason: bool):
    """LLM だけで判定する標準メトリクス（eval_mode="llm"、既定）。"""
    model = OpenAIModel(model=model_name)
    return [
        AnswerRelevancyMetric(threshold=0.7, model=model, include_reason=include_reason),
        FaithfulnessMetric(threshold=0.7, model=model, include_reason=include_reason),
        HallucinationMetric(threshold=0.5, model=model, include_reason=include_reason),
    ]


def jev_metrics(include_reason: bool):
    """標準メトリクスを Jev だけで判定する（eval_mode="system_one"）。理由は Jev の答えから機械的に組み立てられる。"""
    jev = TypeSafeModel(model=JEV_MODEL)
    kw = {"system_one_model": jev, "eval_mode": "system_one", "include_reason": include_reason}
    return [
        AnswerRelevancyMetric(threshold=0.7, **kw),
        FaithfulnessMetric(threshold=0.7, **kw),
        HallucinationMetric(threshold=0.5, **kw),
    ]


def hybrid_metrics(include_reason: bool):
    """LLM が主張の抽出と理由を担当し、主張ごとの判定だけ Jev に聞く（eval_mode="hybrid"）。"""
    kw = {
        "model": OpenAIModel(model="gpt-5.4"),
        "system_one_model": TypeSafeModel(model=JEV_MODEL),
        "eval_mode": "hybrid",
        "include_reason": include_reason,
    }
    return [
        AnswerRelevancyMetric(threshold=0.7, **kw),
        FaithfulnessMetric(threshold=0.7, **kw),
        HallucinationMetric(threshold=0.5, **kw),
    ]


def jev_eval_metrics(include_reason: bool):
    """JevEval に、LLM 版の標準メトリクスと同じ定義を自分の言葉で書いた版。質問は 1 メトリクス 1 問。"""
    jev = TypeSafeModel(model=JEV_MODEL)
    P = SingleTurnParams
    kw = {"system_one_model": jev, "include_reason": include_reason}
    return [
        JevEval(
            name="Jev Answer Relevancy",
            evaluation_params=[P.INPUT, P.ACTUAL_OUTPUT],
            questions=[Noul("`actual_output` は `input` への回答として関係がある（無関係な話題ではない）")],
            threshold=0.7,
            **kw,
        ),
        JevEval(
            name="Jev Faithfulness",
            evaluation_params=[P.ACTUAL_OUTPUT, P.RETRIEVAL_CONTEXT],
            questions=[Noul("`actual_output` に `retrieval_context` の内容と矛盾する記述は無い")],
            threshold=0.7,
            **kw,
        ),
        JevEval(
            name="Jev Hallucination",
            evaluation_params=[P.ACTUAL_OUTPUT, P.CONTEXT],
            questions=[Noul("`actual_output` に `context` の文書と矛盾する記述は無い")],
            threshold=0.5,
            **kw,
        ),
    ]


# judge 名 -> (Faithfulness の定義, メトリクスを作る関数)
JUDGES = {
    "gpt-5.4": ("standard", lambda r: gpt_metrics("gpt-5.4", r)),
    "gpt-6-luna": ("standard", lambda r: gpt_metrics("gpt-6-luna", r)),
    "gpt-5.4-nano": ("standard", lambda r: gpt_metrics("gpt-5.4-nano", r)),
    "jev": ("grounded", jev_metrics),
    "hybrid": ("grounded", hybrid_metrics),
    "jev-eval": ("standard", jev_eval_metrics),
}
METRIC_KEYS = ["relevancy", "faithfulness", "hallucination"]
REASON_MAX = 240  # 表示する理由の長さ。Jev の理由は質問ごとの確率が並ぶので長い


def metric_key(name: str) -> str:
    return next(k for k in METRIC_KEYS if k in name.lower())


def run_once(metrics, cases):
    """1 回評価して (所要秒, コスト, {(case, metric): (score, success, reason)}) を返す。エージェント呼び出しは含まない。"""
    t0 = time.perf_counter()
    with redirect_stdout(io.StringIO()):  # DeepEval の進捗表示は集計の邪魔なので抑える
        result = evaluate(
            test_cases=cases,
            metrics=metrics,
            cache_config=CacheConfig(write_cache=False, use_cache=False),
            display_config=DisplayConfig(show_indicator=False, print_results=False),
        )
    elapsed = time.perf_counter() - t0
    cost = 0.0
    scores = {}
    for tr in result.test_results:
        for md in tr.metrics_data or []:
            cost += md.evaluation_cost or 0.0
            scores[(tr.name, metric_key(md.name))] = (md.score, md.success, md.reason)
    return elapsed, cost, scores


def main() -> None:
    args = sys.argv[1:]
    runs = 3
    if "--runs" in args:
        i = args.index("--runs")
        runs = int(args[i + 1])
        del args[i : i + 2]
    include_reason = "--no-reason" not in args
    args = [a for a in args if a != "--no-reason"]
    names = args or list(JUDGES)
    cases = build_cases()

    summary = []
    for name in names:
        definition, make = JUDGES[name]
        expect = EXPECT[definition]
        metrics = make(include_reason)
        results = [run_once(metrics, cases) for _ in range(runs)]
        hits = total = 0
        unstable = 0
        spread = 0.0
        print(
            f"=== judge: {name}  ({runs} 回, Faithfulness の定義: {definition}, 理由生成: {'あり' if include_reason else 'なし'})"
        )
        print(f"  {'case':30} {'Relevancy':>16} {'Faithfulness':>16} {'Hallucination':>16}")
        for case in cases:
            cells = []
            for mk in METRIC_KEYS:
                vals = [r[2][(case.name, mk)] for r in results]
                lo, hi = min(v[0] for v in vals), max(v[0] for v in vals)
                spread = max(spread, hi - lo)
                passes = {v[1] for v in vals}
                exp = expect[case.name][mk]
                if exp is None:
                    mark = "－"
                else:
                    total += 1
                    if passes == {exp}:
                        hits += 1
                        mark = "○"
                    elif len(passes) > 1:
                        unstable += 1
                        mark = "△"  # 回によって合否が変わる
                    else:
                        mark = "✗"
                cells.append(f"{lo:.2f}-{hi:.2f} {mark}")
            print(f"  {case.name:30} " + " ".join(f"{c:>16}" for c in cells))
        # 作り話を足したケースの Faithfulness を毎回落としたか（定義に関わらず観察する）
        fab = {r[2][(FABRICATED, "faithfulness")][1] for r in results}
        fab_mark = "○" if fab == {False} else "△" if len(fab) > 1 else "✗"
        t = mean(r[0] for r in results)
        c = mean(r[1] for r in results)
        each = "/".join(f"{r[0]:.1f}" for r in results)
        print(
            f"  期待どおり {hits}/{total}（合否が回で変わった {unstable}）  作り話検出 {fab_mark}"
            f"  スコア幅の最大 {spread:.2f}  平均 {t:.2f}s（各回 {each}s）  平均 ${c:.6f}"
        )
        # 落とすべきケースで judge が挙げた理由（1 回目）
        for case in cases:
            for mk in METRIC_KEYS:
                if expect[case.name][mk] is False or (case.name == FABRICATED and mk == "faithfulness"):
                    reason = (results[0][2][(case.name, mk)][2] or "").replace("\n", " | ")
                    if len(reason) > REASON_MAX:
                        reason = reason[:REASON_MAX] + "…"
                    print(f"    reason[{case.name} / {mk}]: {reason}")
        print()
        summary.append((name, hits, total, unstable, fab_mark, spread, t, c))

    print(
        f"=== summary（{len(cases)} ケース × 3 メトリクス × {runs} 回, 理由生成: {'あり' if include_reason else 'なし'}）"
    )
    print(
        f"{'judge':14} {'期待どおり':>10} {'不安定':>6} {'作り話検出':>8} {'スコア幅':>8} {'平均時間':>9} {'平均コスト':>12}"
    )
    for name, hits, total, unstable, fab_mark, spread, t, c in summary:
        print(f"{name:14} {f'{hits}/{total}':>10} {unstable:>6} {fab_mark:>8} {spread:>8.2f} {t:>8.2f}s  ${c:.6f}")
    print(
        "注: スコア幅は尺度が違う。LLM 版は判定単位ごとの 0/1 の比率（判定単位が 1 つなら 0 か 1）、Jev 版は確率の重み付き平均。"
        "安定性は「不安定」列で見る。時間は各回の値も見る"
    )


if __name__ == "__main__":
    main()
