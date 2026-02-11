from dataclasses import dataclass
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import init_chat_model
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver


load_dotenv()


@tool
def get_cat_facts(breed: str) -> str:
    """Получить факты о разведении кошек."""
    return f"Факт о кошках {breed}!"

@tool
def check_compatibility(breed: str, has_children: bool = True, has_other_pets: bool = True) -> str:
    """Оценить, подходит ли порода для семьи с детьми или другими животными."""
    # В реальном приложении здесь была бы логика поиска в БД
    if "сиамская" in breed.lower():
        return f"Порода {breed} очень социальна, но может быть ревнивой. С детьми ладит хорошо, с другими питомцами — требует долгого привыкания."
    return f"Порода {breed} обычно хорошо адаптируется к семейной жизни."

@tool
def get_maintenance_score(breed: str) -> dict:
    """Получить уровень сложности ухода за породой (от 1 до 10) и краткие рекомендации."""
    # Имитация логики оценки
    if "шиншила" in breed.lower() or "персидская" in breed.lower():
        return {
            "score": 9,
            "details": "Требуется ежедневное вычесывание шерсти и чистка глаз.",
            "cost_level": "High"
        }
    return {
        "score": 4,
        "details": "Стандартный уход: чистка ушей и стрижка когтей раз в две недели.",
        "cost_level": "Medium"
    }


@dataclass
class Context:
    """Пользовательский тип контекста рантайма."""

    user_id: str


def create_model():
    """Создать и инициализировать чат-модель."""
    return init_chat_model(
        "gpt-5-mini",
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )


@dataclass
class ResponseFormat:
    """Схема структурированного ответа агента."""

    # Основной ответ помощника (обязательно)
    punny_response: str
    # Дополнительные интересные факты о породах кошек, если они есть
    cat_facts: list[str] | None = None


def create_cat_agent():
    """Создать агента по разведению кошек с инструментами и форматированием ответа."""
    model = create_model()
    checkpointer = InMemorySaver()

    system_prompt = """Ты умный помощник и обладаешь большими знаниями в разведении кошек. Подсказываешь пользователю интересные факты о породах."""

    agent = create_agent(
        model=model,
        system_prompt=system_prompt,
        tools=[get_cat_facts, check_compatibility, get_maintenance_score],
        context_schema=Context,
        response_format=ToolStrategy(ResponseFormat),
        checkpointer=checkpointer,
    )
    return agent


def run_demo_conversation() -> None:
    """Запустить демонстрационный диалог с агентом по кошкам."""
    agent = create_cat_agent()

    # `thread_id` — уникальный идентификатор конкретного диалога.
    config = {"configurable": {"thread_id": "1"}}

    # Первый запрос пользователя о породе кошки.
    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Какие факты знаешь о породе золотая шиншила?",
                }
            ]
        },
        config=config,
        context=Context(user_id="2"),
    )
    print(response["structured_response"])

    # Можно продолжить диалог, используя тот же `thread_id`.
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "Какие факты знаешь о породе сиамская?"}]},
        config=config,
        context=Context(user_id="2"),
    )
    print(response["structured_response"])
    
    for fact in response["structured_response"].cat_facts:
        print(f"😺 {fact}")


if __name__ == "__main__":
    run_demo_conversation()
