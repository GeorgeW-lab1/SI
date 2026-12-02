latest Superintelligence code.


arguments:


    parser.add_argument("dataset", nargs="*", help="local .json/.jsonl/.txt/.gz files or folders (required unless --load)")
    parser.add_argument("--max-examples", type=int, default=20000, help="max conversations used")
    parser.add_argument("--holdout", type=float, default=0.05,
                        help="fraction of conversations held out of the index for --eval-heldout")
    parser.add_argument("--first-turn-only", action="store_true",
                        help="index only first turns (follow-up turns lose their earlier context)")
    parser.add_argument("--data-seed", type=int, default=0, help="seed for sampling and the held-out split")
    parser.add_argument("--save")
    parser.add_argument("--load")
    parser.add_argument("--ask", default="")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--eval-heldout", type=int, default=0, metavar="N",
                        help="gate N held-out prompts and compare zones with reference responses")
    parser.add_argument("--seed", type=int, help="generation seed (sample i uses seed+i)")
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--rep", type=float, default=1.15)
    parser.add_argument("--obey", type=float, default=10.0)
    parser.add_argument("--ctx", type=int, default=1512)
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--bias", type=float, default=16.0)
    parser.add_argument("--gamma", type=float, default=13.5)
    parser.add_argument("--gate", default=True, action="store_true")
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--strict-gate", default=False, action="store_true")
    parser.add_argument("--max-gate", default=True, action="store_true")
    parser.add_argument("--no-max-gate", action="store_true")
    parser.add_argument("--no-ablate", action="store_true",
                        help="skip the knobs-off ablation that attributes gate evidence")
    parser.add_argument("--gate-k", type=int, default=5)
    parser.add_argument("--gate-rounds", type=int, default=3)
