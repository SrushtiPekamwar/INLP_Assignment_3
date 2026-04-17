[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/tTL6Bg44)
# Assignment3_boilerPlate
Deadline: 27 March 2026


### [Hugging face models](https://huggingface.co/Rimuru2303)
### [Wandb runs](https://wandb.ai/srushtipekamwar-iiit-hyderabad/nlp-assignment3/table?nw=nwusersrushtipekamwar)

#### The plots of wandb are in results/wand_plots/
### Actual resuls which I got can be found in final_results/

## Commands for setup
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv --version
```
Output : uv 0.10.9 (f675560f3 2026-03-06)

```bash 
uv sync
```

```bash
cp .env.example .env
```

```bash
# Create module directories
mkdir -p src/task1 src/task2 src/task3

# Create Python package init files
touch src/task1/__init__.py
touch src/task2/__init__.py
touch src/task3/__init__.py

# Create task entry-point scripts (as required by main.py REGISTRY)
touch src/task1/rnn_train.py
touch src/task1/lstm_train.py
touch src/task2/bilstm_train.py
touch src/task2/ssm_train.py
touch src/task3/pipeline.py

# Create config YAML files
touch config/task1/rnn.yaml
touch config/task1/lstm.yaml
touch config/task2/bilstm.yaml
touch config/task2/ssm.yaml
touch config/task3/bilstm.yaml
touch config/task3/ssm.yaml

# Ensure outputs directory exists
mkdir -p outputs/task1_rnn outputs/task1_lstm
mkdir -p outputs/task2_bilstm outputs/task2_ssm
mkdir -p outputs/task3_bilstm outputs/task3_ssm
```

```bash
uv run main.py task1_rnn
uv run main.py task1_rnn --mode train
uv run main.py task1_rnn --mode evaluate

uv run main.py task1_lstm --mode both
uv run main.py task1_lstm --mode train
uv run main.py task1_lstm --mode evaluate

uv run main.py task2_ssm --mode both
uv run main.py task2_ssm --mode train
uv run main.py task2_ssm --mode evaluate

uv run main.py task2_bilstm --mode both
uv run main.py task2_bilstm --mode train
uv run main.py task2_bilstm --mode evaluate

uv run main.py task3_bilstm
uv run main.py task3_ssm
```

## Manual Model Uploads (Task 2)
Since automatic uploads are disabled in `src/task2/`, you can manually upload your best checkpoints to Hugging Face Hub using the `upload_checkpoint.py` script once training is complete.

### Commands
```bash
# Upload SSM Model
python upload_checkpoint.py --file "outputs/task2_ssm/best_checkpoint.pt" --repo "Rimuru2303/task2-ssm-nwp-final"

# Upload Bi-LSTM Model
python upload_checkpoint.py --file "outputs/task2_bilstm/best_checkpoint.pt" --repo "Rimuru2303/task2-bilstm-mlm-final"
```



## Checking token width 
```bash
(base) srushtipekamwar@Srushtis-MacBook-Air Assignment3-Antigravity % uv run python -c "
errors = 0
with open('data/plain.txt') as pf, open('data/cipher_00.txt') as cf:
    for i, (p, c) in enumerate(zip(pf, cf)):
        p_line = p.strip()
        c_line = c.strip()
        num_spaces = p_line.count(' ')
        num_letters = len(p_line) - num_spaces

        # Predicted length based on the rule
        expected_len = (num_letters * 2) + (num_spaces * 1)

        if len(c_line) != expected_len:
            print(f'Error Line {i}: Expected {expected_len}, got {len(c_line)}')
            errors += 1
if errors == 0:
    print('✅ SUCCESS! All lines in the file follow the 1-digit space / 2-digit letter rule.')
else:
    print(f'❌ FOUND {errors} lines that do not match the rule.')
"

✅ SUCCESS! All lines in the file follow the 1-digit space / 2-digit letter rule.
```
Space is 1-digit and letters are 2-digits