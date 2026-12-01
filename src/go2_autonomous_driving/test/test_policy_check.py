"""baseline / QuietPaw / LongStride checkpoint shape checks."""

from types import SimpleNamespace

import pytest

from go2_autonomous_driving.policy_check import check_policy_shape


def checkpoint_shape(inputs=48):
    return dict(
        infos=dict(
            quietpaw={"stride": {"gait_period": .7}},
            quietpaw_agent={"actor": {"class_name": "MLPModel", "hidden_dims": [64, 32]}},
        ),
        actor_state_dict={
            "mlp.0.weight": SimpleNamespace(shape=(64, inputs)),
            "mlp.4.weight": SimpleNamespace(shape=(12, 32)),
        },
    )


def test_saved_network_sizes_are_used():
    check_policy_shape(checkpoint_shape())


def test_baseline_inputs_rejected():
    with pytest.raises(ValueError, match="48-input"):
        check_policy_shape(checkpoint_shape(inputs=47))


def test_non_longstride_checkpoint_rejected():
    state = checkpoint_shape()
    del state["infos"]["quietpaw"]["stride"]
    with pytest.raises(ValueError, match="LongStride"):
        check_policy_shape(state)


def test_quietpaw_and_longstride_cannot_be_interchanged():
    state = checkpoint_shape()
    with pytest.raises(ValueError, match="LongStride"):
        check_policy_shape(state, "quietpaw")
    del state["infos"]["quietpaw"]["stride"]
    check_policy_shape(state, "quietpaw")
    with pytest.raises(ValueError, match="LongStride"):
        check_policy_shape(state, "quietpaw_long")


def test_baseline_accepts_47_inputs_only():
    state = dict(infos={}, actor_state_dict={
        "mlp.0.weight": SimpleNamespace(shape=(512, 47)),
        "mlp.6.weight": SimpleNamespace(shape=(12, 128)),
    })
    check_policy_shape(state, "baseline")
    state["actor_state_dict"]["mlp.0.weight"].shape = (512, 48)
    with pytest.raises(ValueError, match="47-input"):
        check_policy_shape(state, "baseline")
