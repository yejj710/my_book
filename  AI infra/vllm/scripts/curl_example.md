# 列几个常用的curl脚本



## think

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimax-m3",
    "messages": [{"role": "user", "content": "Answer the following multiple choice question. The last line of your response should be of the following format: ‘Answer: $LETTER’ (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\nYou perform a high-throughput experiment on white lupine to find genes contributing to resistance to the fungal disease anthracnose. As a result, you receive three candidate genes of unknown function – G1, G2, and G3. You create three knock-out mutants, g1, g2, and g3, and a set of double-mutants, g1g2, g1g3, and g2g3. You know that at least one of these genes is a transcription factor acting upstream of (an)other gene(s). You start to test those mutant plants: do they have a higher sensitivity to anthracnose than the wild-type because they cannot produce certain gene products? \nAfter tests with the pathogen, you receive the following results where 100% is the level of resistance to the pathogen in control; 50% is half of the control’s resistance; 25% is a quarter of the control’s resistance; 0% ‒ all plants show signs of infection:\n- resistance of g1: 75% of control\n- resistance of g2: 0% from control\n- resistance of g3: 50% from control\n-resistance of g1g3: 10% from control\n- resistance of g2g3: 0% from control\n- resistance of g1g2: 0% from control\n\nWhich conclusion regarding those genes’ interaction can you draw from this experiment?\n\n\nA) G2 is a transcription factor, G1 and G3 show gene redundancy, G1 is epistatic towards G3\nB) G2 is a transcription factor, G1 and G3 show pleiotropy, G1 is epistatic towards G3\nC) G2 is a transcription factor, G1 and G3 has the same promoter, G3 is epistatic towards G1\nD) G1 is a transcription factor, G2 and G3 show pleiotropy, G2 is epistatic towards G1"}],
    "max_tokens": 1000,
    "stream": false,
    "top_p": 0.95,
    "temperature": 0.6,
    "chat_template_kwargs": {"thinking_mode": "enabled"}
  }'


# | python -m json.tool --no-ensure-ascii
```





## tool-call测试

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimax-m3",
    "messages": [{"role": "user", "content": "上海什么天气？"}],
    "max_tokens": 300,
    "stream": false,
    "tool_choice": "auto",
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "城市现在是什么天气",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "国家或者城市，比如云南，贵州"
                        }
                    },
                    "required": ["location"],
                    "additionalProperties": false
                }
            }
        }
    ],
    "chat_template_kwargs": {"thinking_mode": "disabled"}
  }'
#   | python -m json.tool --no-ensure-ascii
```

