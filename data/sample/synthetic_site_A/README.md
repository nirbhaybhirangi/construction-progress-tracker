# SYNTHETIC site A

Every image in this folder is **synthetic**: drawn procedurally with OpenCV by
`scripts/make_synthetic_site.py` (`src/cpt/synthetic.py`). They are not photographs.

The sequence shows one site at successive stages (foundation, framework, brickwork, plastering,
finishing), each shot with a slightly different camera pose, lighting and sensor noise. Frame 05
re-photographs frame 04 with no construction change, to exercise the "no progress" branch. The two
`synthetic_invalid_*` frames are deliberately blurred and under-exposed for the validation demo.

`manifest.csv` lists the capture date and the stage label the renderer used. These labels stand in
for a trained stage classifier in the demo. Regenerate the folder with:

```bash
python scripts/make_synthetic_site.py --out data/sample/synthetic_site_A
```
