"""pytest 経由で DeepEval を回す。judge を Jev（eval_mode="system_one"）にした版。"""

import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import TypeSafeModel
from deepeval.test_case import LLMTestCase
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM


@tool
def search_doc(query: str) -> str:
    """社内ドキュメントを検索します。"""
    return "有給休暇は入社6ヶ月後に10日付与されます。"


llm = ChatLiteLLM(model="openai/gpt-5-mini")
agent = create_agent(
    model=llm,
    tools=[search_doc],
    system_prompt="必ず search_doc で社内ドキュメントを検索し、その結果だけを根拠に 1〜2 文で答える。",
)

# 標準メトリクスに Jev を渡し、eval_mode="system_one" で LLM を使わず判定する
jev = TypeSafeModel(model="jev-1.13.0")


@pytest.mark.parametrize(
    ("question", "expected_substr"),
    [
        ("有給休暇は何日？", "10日"),
        ("入社後いつから有給？", "6ヶ月"),
    ],
)
def test_answer_quality(question: str, expected_substr: str) -> None:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    answer = str(result["messages"][-1].content)
    contexts = [str(m.content) for m in result["messages"] if getattr(m, "type", None) == "tool"]
    test_case = LLMTestCase(
        input=question,
        actual_output=answer,
        expected_output=expected_substr,
        retrieval_context=contexts,
    )
    assert_test(
        test_case,
        [
            AnswerRelevancyMetric(threshold=0.7, system_one_model=jev, eval_mode="system_one"),
            FaithfulnessMetric(threshold=0.7, system_one_model=jev, eval_mode="system_one"),
        ],
    )
