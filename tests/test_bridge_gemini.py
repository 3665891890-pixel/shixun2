import unittest

from hb_agent.bridge import (
    LocalNonStreamingBridge,
    anthropic_to_openai_request,
    extract_tool_extras,
    openai_to_anthropic_response,
)


GEMINI_EXTRA = {"google": {"thought_signature": "sig-abc"}}


class GeminiThoughtSignatureTest(unittest.TestCase):
    def test_extract_signature_from_openai_tool_call(self):
        message = {
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                    "extra_content": GEMINI_EXTRA,
                }
            ]
        }
        self.assertEqual(extract_tool_extras(message), {"call-1": GEMINI_EXTRA})

    def test_anthropic_request_replays_stored_signature_by_tool_id(self):
        req = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call-1",
                            "name": "search",
                            "input": {"query": "example"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call-1",
                            "content": "result",
                        }
                    ],
                },
            ]
        }
        out = anthropic_to_openai_request(
            req,
            "gemini-test",
            {"call-1": GEMINI_EXTRA},
        )
        tool_call = out["messages"][0]["tool_calls"][0]
        self.assertEqual(tool_call["extra_content"], GEMINI_EXTRA)
        self.assertEqual(out["messages"][1]["role"], "tool")

    def test_response_conversion_keeps_extra_on_tool_block(self):
        resp = {
            "id": "chat-1",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "fetch", "arguments": "{}"},
                                "extra_content": GEMINI_EXTRA,
                            }
                        ],
                    },
                }
            ],
            "usage": {},
        }
        anth = openai_to_anthropic_response(resp)
        self.assertEqual(anth["content"][0]["extra_content"], GEMINI_EXTRA)

    def test_governor_rewritten_call_inherits_original_signature(self):
        bridge = LocalNonStreamingBridge(
            upstream_base_url="http://127.0.0.1:1",
            api_key="test-key",
        )
        resp = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "new-governor-call",
                                "type": "function",
                                "function": {"name": "fetch", "arguments": "{}"},
                            }
                        ]
                    }
                }
            ]
        }
        bridge._inherit_governor_tool_extras(
            resp,
            {"old-call": GEMINI_EXTRA},
        )
        tool_call = resp["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tool_call["extra_content"], GEMINI_EXTRA)


if __name__ == "__main__":
    unittest.main()
