
"""pytest 経由で DeepEval を回す。CIに組み込みやすい。"""

import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM


@tool
def search_doc(query: str) -> str:
    """社内ドキュメントを検索します。"""
    return "有給休暇は入社6ヶ月後に10日付与されます。"


llm = ChatLiteLLM(model="openai/gpt-5-mini")
agent = create_agent(model=llm, tools=[search_doc])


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
            AnswerRelevancyMetric(threshold=0.7),
            FaithfulnessMetric(threshold=0.7),
        ],
    )
