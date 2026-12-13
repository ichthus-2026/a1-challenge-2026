# From State to Vision: End-to-End Reinforcement Learning for Autonomous Racing

End-to-end racing policies trained with reinforcement learning, submitted by team ICHTHUS
(Soongsil University) to the finals of the **2026 A1 Challenge**, held as part of the
8th Prime Minister's Cup Autonomous Driving Competition on MORAI SIM.

**[Project page](https://ichthus-2026.github.io/a1-challenge-2026/)** ·
[Competition website](https://autonomouscar.or.kr/) ·
[Competition broadcast](https://www.youtube.com/watch?v=UlmeBVVIf6E)

| Result | |
|---|---|
| Final ranking | 4th of 10 finalist teams |
| Sangam final | started 3rd on the grid, finished **2nd** |

## Policies

Each policy is a single neural network from observation to control, with no path planner,
no rule-based controller and no output filter. Both output two continuous actions: a
steering delta and one combined throttle/brake value.

- **Yongin Grand Prix: state-based policy.** QR-SAC, a reproduction of GT Sophy
  (Wurman et al., *Nature* 2022). The 943-d observation holds the vehicle state,
  track-relative features, a 5-rail lookahead computed from a built-in track map, and one
  opponent slot. An ego encoder and an opponent encoder feed a GRU and a 4×2048 MLP. The
  actor has 20.4M parameters and runs at 30 Hz.
- **Sangam: vision-based policy (final submission).** A frozen DINOv3 ViT-S/16 with a
  region-token localizer that finds opponents as a patch heatmap, so opponents are seen
  through the camera only. The policy was initialized by imitation of a privileged
  teacher, then trained with asymmetric RL in which only the critic sees the privileged
  state. The actor has 16.3M trainable parameters and runs at 20 Hz.

Architecture figures and training details are on the [project page](https://ichthus-2026.github.io/a1-challenge-2026/).

## Repository layout

```
yongin/                       Yongin state-based policy
  gtsophy_sac/                actor and quantile-critic networks, QR-SAC agent and losses, config
  morai_rl/                   environment, observation features, reward, virtual opponents, UDP transport
  configs/                    training config and spawn pools
  tools/                      race-time inference (VehicleInfo UDP in, ManualControl UDP out)
  weights/yongin_solo/        config of the submitted checkpoint and its launch script
sangam/                       Sangam vision policy
  gtsophy_sac/                vision QR-SAC agent, recurrent vision actor, config
  morai_gt7_sophy/            vision agent utilities and camera adapter
  vision_bc/runtime/          region-token encoder (frozen DINOv3 + opponent localizer)
  morai_rl/                   observation features, camera UDP, reward, transport
  tools/                      real-time vision inference; pure-pursuit NPC driver for testing
  weights/vision_dinov3_1vs3/ launch scripts used at the competition
docs/                         project page (GitHub Pages)
```

## Not included

This is the code we submitted, minus what we cannot or should not publish, so it does not
run out of the box.

- Model weights (`*.pt`)
- MORAI map data (MGeo) and MORAI SIM project files
- Simulator management tools, the distributed training launcher and internal server addresses

The Sangam encoder loads DINOv3 through `torch.hub`; its weights are distributed by Meta
under the DINOv3 License.

## Running a submitted policy

At the competition each policy was started on Windows with its launch script and a checkpoint:

```powershell
# Yongin
powershell -ExecutionPolicy Bypass -File yongin\weights\yongin_solo\run_yongin_solo.ps1 <checkpoint.pt>

# Sangam
powershell -ExecutionPolicy Bypass -File sangam\weights\vision_dinov3_1vs3\run_sangam_ego_solo.ps1 <checkpoint.pt>
```

## License

- Code: MIT, see [LICENSE](LICENSE).
- Project page (`docs/`): adapted from the [Nerfies](https://github.com/nerfies/nerfies.github.io)
  template and licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- The broadcast clips and stills on the project page come from the competition broadcast by
  산업방송 채널i and are covered by neither license.
