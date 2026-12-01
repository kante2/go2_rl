"""Check that a checkpoint matches the selected policy family before export.

Moved from go2_autodrive (simulation/go2_mujuco_udp_runner.py); used by
scripts/prepare_go2_model_policy.py.
"""


def check_policy_shape(model_state, model="quietpaw_long"):
    infos = model_state.get("infos") or {}
    saved = infos.get("quietpaw")
    if model == "baseline":
        actor = model_state["actor_state_dict"]
        input_shape = tuple(actor["mlp.0.weight"].shape)
        output_shape = tuple(actor["mlp.6.weight"].shape)
        if saved is not None or input_shape != (512, 47) or output_shape != (12, 128):
            raise ValueError("baseline에는 Go2 Flat 47-input/12-action PT가 필요합니다")
        return
    if saved is None or "quietpaw_agent" not in infos:
        raise ValueError("QuietPaw / LongStride 학습 설정이 저장된 PT가 필요합니다")
    if ("stride" in saved) != (model == "quietpaw_long"):
        raise ValueError("선택한 QuietPaw 종류와 PT의 LongStride 설정이 다릅니다")
    actor_cfg = infos["quietpaw_agent"]["actor"]
    hidden_dims = actor_cfg["hidden_dims"]
    if actor_cfg["class_name"] != "MLPModel" or not hidden_dims:
        raise ValueError("Expected a QuietPaw MLPModel actor")
    actor = model_state["actor_state_dict"]
    input_shape = tuple(actor["mlp.0.weight"].shape)
    output_shape = tuple(actor[f"mlp.{2 * len(hidden_dims)}.weight"].shape)
    if input_shape != (hidden_dims[0], 48) or output_shape != (12, hidden_dims[-1]):
        raise ValueError(
            "This runner requires a QuietPaw "
            "48-input/12-action policy"
        )
