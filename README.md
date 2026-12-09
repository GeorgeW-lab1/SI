latest Superintelligence code.

python bpe_vm.py train --vocab 3000 WizardLM_evol_instruct_V2_143k.jsonl

python bpe_vm.py lm-train WizardLM_evol_instruct_V2_143k.jsonl --model model.json --out lm.npz

python bpe_vm.py generate model.json lm.npz --prompt "Write a function" --max-new 1200
