from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

# 创建自定义的 Anthropic Provider，使用七牛云的 API
custom_provider = AnthropicProvider(
    api_key='sk-7b0bd4b3f87b3d00d4ec866ed4df1d6510c43aafa6bd325178b9903af76627b8',
    base_url='https://api.qnaigc.com'
)

model = AnthropicModel('z-ai/glm-4.7', provider=custom_provider)

# 创建 Agent
agent = Agent(
    model,
    instructions='Be concise, reply with one sentence.',
)
result = agent.run_sync('What do you think of the united states of america?')  
print(result.output)
"""
The United States of America is a country in North America.
"""