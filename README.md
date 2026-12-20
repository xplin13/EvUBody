<a href="https://xplin13.github.io/EvUBody/"><img width="100%" src="docs/cover.jpg" alt="EvUBody — Resolving Kinematic Ambiguity in Event-Assisted Joint Upper-Body and Hand Reconstruction · ICLR 2027"></a>

<p align="center">
  <a href="https://xplin13.github.io/"><strong>Xiaopeng Lin</strong></a>, Aobotao Dai, Ruoqi Yang, et al.
</p>
<p align="center">
  <a href="https://xplin13.github.io/EvUBody/"><strong>Project page</strong></a>
  &nbsp; · &nbsp;
  <a href="https://xplin13.github.io/EvUBody/#gallery"><strong>Video gallery</strong></a>
  &nbsp; · &nbsp;
  <a href="#resources"><strong>Dataset &amp; weights</strong></a>
  &nbsp; · &nbsp;
  <a href="#citation"><strong>Citation</strong></a>
</p>

**EvUBody** is a dataset and benchmark for reconstructing 3D upper-body and hand motion from sparse RGB frames and event streams. When an arm moves, even a fixed grip can generate strong events around the fingers. EvUBody tracks both hands together with the upper body to distinguish those motions.

[![Synchronized RGB, events, reference pose and RGB with pose overlay from the same cup sequence](docs/gallery.gif)](https://xplin13.github.io/EvUBody/#gallery)

<p align="center"><em>RGB &nbsp; · &nbsp; Events &nbsp; · &nbsp; Reference pose &nbsp; · &nbsp; RGB + pose</em></p>

## Resources

| Resource | Host | Availability |
| --- | --- | --- |
| [Interactive video gallery](https://xplin13.github.io/EvUBody/#gallery) | GitHub Pages | 10 recordings |
| [EvUBody dataset][dataset] | 🤗 Hugging Face | Coming soon |
| [Model weights][weights] | 🤗 Hugging Face | Coming soon |
| Training and inference code | GitHub | Coming soon |

<!-- When the releases go live, update the availability labels above and the two URLs in docs/links.js. -->
[dataset]: https://xplin13.github.io/EvUBody/#hf-dataset
[weights]: https://xplin13.github.io/EvUBody/#hf-weights

## Dataset

The two subsets span **2,436 sequences** and **15.18 hours**. Each pose has 57 nodes, with 15 for the body and 21 for each hand.

| Subset | Sequences | Events | Pose references |
| --- | ---: | --- | --- |
| EvUBody-Interact | 1,809 | Captured by an event camera | Markerless fitting from eight RGB views |
| EvUBody-OakInk2 | 627 | Simulated from top-view RGB video | OakInk2 SMPL-X and MANO annotations |

**Interact** covers 120 tasks across 12 categories in normal and low light. Its 15 participants are split into disjoint training, validation and test groups. **OakInk2** uses events simulated from the full video before sparse RGB sampling.

[**Explore the recordings**](https://xplin13.github.io/EvUBody/#gallery) to compare RGB, events, the reference skeleton and the projected pose at the same timestamp. Each example shows dataset annotations. Use the frame controls to inspect occlusions and fast finger movements.

## Method

The most recent RGB frame anchors the hand regions. Short and long event windows capture motion between frames. Spatial and causal temporal attention combine the observations, and the hand decoder predicts finger articulation relative to each wrist.

[![Causal reconstruction with sparse RGB, global and local event features, and joint body–hand decoding](docs/method.webp)](https://xplin13.github.io/EvUBody/#method)

## Results

We retain one in three RGB frames at the original exposure (EV0) and evaluate at timestamps where RGB is withheld. Both metrics cover the full 57-node pose. Errors are in millimeters. Lower is better.

| Subset | Input | MPJPE ↓ | PA-MPJPE ↓ |
| --- | --- | ---: | ---: |
| Interact · test | RGB only | 41.79 | 25.54 |
| | RGB + events | **38.68** | **22.72** |
| OakInk2 · validation | RGB only | 23.40 | 14.53 |
| | RGB + events | **20.97** | **13.57** |

## Citation

```bibtex
@inproceedings{lin2027evubody,
  title = {{EvUBody}: Resolving Kinematic Ambiguity in Event-Assisted Joint Upper-Body and Hand Reconstruction},
  author = {Lin, Xiaopeng and Dai, Aobotao and Yang, Ruoqi and others},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}
```

<details>
<summary>Preview the project page locally</summary>

The page is a static site in [docs/](docs/). From the repository root, run the following command and open [localhost:8000](http://localhost:8000/).

```bash
python3 -m http.server 8000 --directory docs
```

For frame seeking, use a server with HTTP byte-range support, such as GitHub Pages. The layout draws on [Clarity](https://github.com/lorenmt/clarity-template) and [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template). The page uses [Manrope](docs/manrope-license.txt).

</details>
