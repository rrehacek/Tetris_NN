python .\tetris_neuro_22.py --display-mode headless
python .\tetris_neuro_22.py --display-mode one
python .\tetris_neuro_22.py --display-mode all


To have extra logs:
python .\tetris_neuro_22.py --display-mode headless --log-games
python .\tetris_neuro_22.py --display-mode one --log-games
python .\tetris_neuro_22.py --display-mode all --log-games

Agents in each generation are evaluated against the same five piece sequences
(up to 1,000 pieces per game; exhausting a sequence ends that game).
The top ten are then evaluated against a separate, fixed set of five validation
sequences; validation scores are reported but do not affect evolutionary
selection. A seed makes both sequence sets reproducible:

python .\tetris_neuro_22.py --display-mode headless --seed 42
python .\tetris_neuro_22.py --display-mode one --seed 42
python .\tetris_neuro_22.py --display-mode all --seed 42

python .\tetris_neuro_22.py --display-mode headless --plot


# TODO:

- implement results presentation in the end
- save the best model
- let the model play infinitelly long