"""Small but complete example of using Pydantic AI to build a support agent for a bank.

Run with:

    uv run -m pydantic_ai_examples.bank_support
"""

import sqlite3
from dataclasses import dataclass

import logfire
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart

# 配置 Logfire
logfire.configure()  # 配置 Logfire SDK
logfire.instrument_pydantic_ai()  # 启用 Pydantic AI 的 instrumentation
logfire.instrument_sqlite3()  # 启用 SQLite 的 instrumentation，用于监控数据库查询


@dataclass
class DatabaseConn:
    """A wrapper over the SQLite connection."""

    sqlite_conn: sqlite3.Connection

    async def customer_name(self, *, id: int) -> str | None:
        res = cur.execute('SELECT name FROM customers WHERE id=?', (id,))
        row = res.fetchone()
        if row:
            return row[0]
        return None

    async def customer_balance(self, *, id: int) -> float:
        res = cur.execute('SELECT balance FROM customers WHERE id=?', (id,))
        row = res.fetchone()
        if row:
            return row[0]
        else:
            raise ValueError('Customer not found')


@dataclass
class SupportDependencies:
    customer_id: int
    db: DatabaseConn
    print("SupportDependencies")


class SupportOutput(BaseModel):
    support_advice: str
    """Advice returned to the customer"""
    block_card: bool
    """Whether to block their card or not"""
    risk: int
    """Risk level of query"""
    print("SupportOutput")

# 创建自定义的 Anthropic Provider，使用七牛云的 API
custom_provider = AnthropicProvider(
    api_key='sk-7b0bd4b3f87b3d00d4ec866ed4df1d6510c43aafa6bd325178b9903af76627b8',
    base_url='https://api.qnaigc.com'
)
print("AnthropicProvider")


# 创建 Anthropic Model，使用自定义的 provider
model = AnthropicModel('claude-3-5-sonnet-20241022', provider=custom_provider)
print("AnthropicModel")


support_agent = Agent(
    model,
    deps_type=SupportDependencies,
    output_type=SupportOutput,
    instructions=(
        'You are a support agent in our bank, give the '
        'customer support and judge the risk level of their query. '
        "Reply using the customer's name."
    ),
)
print("support_agent = Agent")


@support_agent.instructions
async def add_customer_name(ctx: RunContext[SupportDependencies]) -> str:
    print(f"add_customer_name id: {ctx.deps.customer_id}")
    customer_name = await ctx.deps.db.customer_name(id=ctx.deps.customer_id)
    print(f"add_customer_name name: {customer_name}")
    return f"The customer's name is {customer_name!r}"


@support_agent.tool
async def customer_balance(ctx: RunContext[SupportDependencies]) -> str:
    print("customer_balance entered")
    """Returns the customer's current account balance."""
    balance = await ctx.deps.db.customer_balance(
        id=ctx.deps.customer_id,
    )
    print("customer_balance exited")
    return f'${balance:.2f}'


def print_messages(messages):
    """打印 Agent 发送给 LLM 和 LLM 返回的消息"""
    import json
    
    print("\n" + "=" * 80)
    print("消息历史 (Message History)")
    print("=" * 80)
    
    for i, msg in enumerate(messages, 1):
        print(f"\n--- 消息 {i} ---")
        
        if isinstance(msg, ModelRequest):
            print("类型: ModelRequest (发送给 LLM)")
            if msg.instructions:
                print(f"Instructions: {msg.instructions}")
            print("Parts:")
            for part in msg.parts:
                part_type = type(part).__name__
                if isinstance(part, ToolReturnPart):
                    print(f"  - {part_type}: tool_name={part.tool_name}, content={part.content[:100] if len(str(part.content)) > 100 else part.content}")
                elif hasattr(part, 'content'):
                    content = part.content
                    if isinstance(content, str) and len(content) > 200:
                        content = content[:200] + "..."
                    print(f"  - {part_type}: {content}")
                else:
                    print(f"  - {part_type}: {part}")
        
        elif isinstance(msg, ModelResponse):
            print("类型: ModelResponse (LLM 返回)")
            if msg.model_name:
                print(f"模型: {msg.model_name}")
            if msg.text:
                text = msg.text
                if len(text) > 200:
                    text = text[:200] + "..."
                print(f"文本内容: {text}")
            print("Parts:")
            for part in msg.parts:
                part_type = type(part).__name__
                if isinstance(part, ToolCallPart):
                    args = part.args
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except:
                            pass
                    print(f"  - {part_type}: tool_name={part.tool_name}, args={args}")
                elif hasattr(part, 'content'):
                    content = part.content
                    if isinstance(content, str) and len(content) > 200:
                        content = content[:200] + "..."
                    print(f"  - {part_type}: {content}")
                else:
                    print(f"  - {part_type}: {part}")
            if msg.usage:
                print(f"Token 使用: input={msg.usage.input_tokens}, output={msg.usage.output_tokens}")
    
    print("\n" + "=" * 80 + "\n")


if __name__ == '__main__':
    print("1")
    with sqlite3.connect(':memory:') as con:
        cur = con.cursor()
        cur.execute('CREATE TABLE customers(id, name, balance)')
        cur.execute("""
            INSERT INTO customers VALUES
                (123, 'John', 123.45)
        """)
        con.commit()

        print("2")
        deps = SupportDependencies(customer_id=123, db=DatabaseConn(sqlite_conn=con))
        print("3")
        result = support_agent.run_sync('What is my balance?', deps=deps)
        print("4")
        print(result.output)
        
        # 打印消息历史
        print_messages(result.all_messages())
        """
        support_advice='Hello John, your current account balance, including pending transactions, is $123.45.' block_card=False risk=1
        """
        print("5")  
        result = support_agent.run_sync('I just lost my card!', deps=deps)
        print("6")
        print(result.output)
        
        # 打印消息历史
        print_messages(result.all_messages())
        print("7")
        """
        support_advice="I'm sorry to hear that, John. We are temporarily blocking your card to prevent unauthorized transactions." block_card=True risk=8
        """