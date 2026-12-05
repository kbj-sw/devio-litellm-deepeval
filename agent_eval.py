"""DeepEval で LangGraph エージェントの応答品質を評価する。

メトリクス:
- AnswerRelevancyMetric: 質問に関連した回答か
- FaithfulnessMetric: コンテキストに忠実か（ハルシネーションがないか）
- HallucinationMetric: 矛盾した情報を含まないか
"""

from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM


@tool
def search_doc(query: str) -> str:
    """社内ドキュメントを検索します。"""
    docs = {
        "有給": "有給休暇は入社6ヶ月後に10日付与されます。",
        "リモート": "リモートワークは週3日まで可能です。",
    }
    for k, v in docs.items():
        if k in query:
            return v
    return "情報が見つかりませんでした"


llm = ChatLiteLLM(model="openai/gpt-5-mini")
agent = create_agent(model=llm, tools=[search_doc])


def run_agent(question: str) -> tuple[str, list[str]]:
    """エージェントを実行し、(回答, 取得したコンテキスト) を返す。"""
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    final = str(result["messages"][-1].content)
    # ツール出力（コンテキスト）を抽出
    contexts = [str(m.content) for m in result["messages"] if getattr(m, "type", None) == "tool"]
    return final, contexts


# 評価対象のテストケース
test_cases: list[LLMTestCase] = []
for q, expected in [
    ("有給休暇のルールを教えて", "入社6ヶ月後に10日付与"),
    ("リモートワークの可能日数は？", "週3日まで可能"),
]:
    answer, contexts = run_agent(q)
    test_cases.append(
        LLMTestCase(
            input=q,
            actual_output=answer,
            expected_output=expected,
            retrieval_context=contexts,
            context=contexts,
        )
    )

# 評価実行: judge モデルは OPENAI_API_KEY を使った DeepEval デフォルト
# （高性能な GPT が自動選択される）。
# 別プロバイダーに切替えたい場合は LiteLLMModel を import して
# AnswerRelevancyMetric(model=LiteLLMModel(model="anthropic/claude-sonnet-4-6"))
# のように渡せる。
results = evaluate(
    test_cases=test_cases,
    metrics=[
        AnswerRelevancyMetric(threshold=0.7),
        FaithfulnessMetric(threshold=0.7),
        HallucinationMetric(threshold=0.5),
    ],
)
print(results)
