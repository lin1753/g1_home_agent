#!/usr/bin/env python
"""scripts/verify_vision_agent.py — V5 视觉闭环端到端离线 Mock 验证（含无 GT 泄露 & 图像窗口裁剪断言）。"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.agent_loop import run_agent  # noqa: E402
from agent.llm_client import MockLLMClient, OpenAILLMClient  # noqa: E402
from agent.memory import RollingContextCompactor  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402


def main() -> None:
    print("=== V5 Vision Agent Offline Verification ===")
    # 1. Test OpenAILLMClient tool_result image extraction format
    sample_msgs = [
        {"role": "user", "content": "找出红水壶"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tc1", "name": "scan_view", "input": {"mode": "pan"}}]},
        {
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "tc1",
                "content": [
                    {"type": "text", "text": "{\"success\": true}"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}},
                ],
            }],
        },
    ]
    oai_msgs = OpenAILLMClient._to_openai_messages("sys", sample_msgs)
    assert oai_msgs[3]["role"] == "tool" and isinstance(oai_msgs[3]["content"], str), oai_msgs[3]
    assert oai_msgs[4]["role"] == "user" and any(p.get("type") == "image_url" for p in oai_msgs[4]["content"]), oai_msgs[4]
    print("  [PASS] OpenAILLMClient splits tool_result image -> follow-up user(image_url)")

    # 2. Test RollingContextCompactor sliding image window pruning (max_recent_images=2)
    comp = RollingContextCompactor(mode="layered", trigger_turns=20, keep_recent=4, max_recent_images=2)
    msgs_img = [{"role": "user", "content": "init"}]
    for k in range(4):
        msgs_img.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{k}", "name": "inspect_view", "input": {}}]})
        msgs_img.append({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": f"t{k}",
                "content": [
                    {"type": "text", "text": "{\"ok\": true}"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": f"IMG{k}"}},
                ],
            }],
        })
    pruned = comp.maybe_compact(msgs_img)
    kept_imgs = sum(1 for m in pruned if RollingContextCompactor._msg_has_image(m))
    assert kept_imgs == 2 and comp.images_pruned_count == 2, (kept_imgs, comp.images_pruned_count)
    print("  [PASS] RollingContextCompactor keeps only 2 recent images and folds older ones")

    # 3. End-to-end vision mode agent run with mock detector & mock VLM
    sim = G1HomeSim(perception_mode="vision")
    try:
        # Ensure zero GT object leakage in initial prompt & NOT_OBSERVED_YET before scanning Fridge Juice
        client = MockLLMClient([
            {"tool_calls": [{"name": "get_object_info", "input": {"object_name": "Juice"}}]},
            {"tool_calls": [{"name": "scan_view", "input": {"mode": "pan"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "GlassCup"}}]},
            {"tool_calls": [{"name": "pickup", "input": {"object_name": "GlassCup"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "DiningTable"}}]},
            {"tool_calls": [{"name": "put_down", "input": {"receptacle_name": "DiningTable"}}]},
            {"text": "已通过视觉扫视定位 GlassCup 并放到餐桌。"},
        ], supports_vision=True)

        run_log = run_agent(
            sim,
            "帮我把玻璃杯放到餐桌上",
            max_steps=10,
            llm_client=client,
            perception_mode="vision",
            vision_backend="mock",
            predicates=[{"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"}, {"type": "not_holding"}],
            verbose=True,
        )
        # Check no Juice GT leaked in first prompt
        first_txt = client.call_history[0]["first_user_text"]
        assert "Juice" not in first_txt and "HoneyBottle" not in first_txt, f"GT leaked: {first_txt}"
        # Check step 1 returned NOT_OBSERVED_YET for hidden Juice
        assert run_log["log"][0]["tool_result"]["error"] == "NOT_OBSERVED_YET", run_log["log"][0]
        # Check images reached the VLM
        assert any(h["has_images"] for h in client.call_history), "No SoM image delivered to VLM!"
        # Check physical ground truth passed using vision-estimated 3D coords!
        assert run_log["ground_truth"]["all_passed"], run_log["ground_truth"]
        print("  [PASS] End-to-end vision loop (no GT leak + NOT_OBSERVED_YET + SoM VLM + physical pick/place)")
        print("  Vision metrics:", json.dumps(run_log["vision_metrics"], ensure_ascii=False))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
