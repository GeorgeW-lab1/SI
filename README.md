latest Superintelligence code.

python bpe_vm.py train --vocab 3000 alpaca_gpt4_data.json

python bpe_vm.py lm-train alpaca_gpt4_data.json --model model.json --out lm.npz

python bpe_vm.py generate model.json lm.npz --prompt "Write a function" --max-new 1200
