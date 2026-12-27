# Bergentrück Chess Engine

## Overview

Bergentruck (Bergentrück) is a Rust chess engine developed by ZackGabri and Tamplite Siphron Kents, the latter of whom developed the [Dragonrose chess engine](https://github.com/TampliteSK/dragonrose_cpp).
Bergentruck currently supports standard chess, Chess960 / Fischer random chess (FRC), and double Fischer random chess (DFRC).

## Specifications

### Strength

|  Version  | CCRL 2+1 (Est.) | COPE Bullet | COPE Rapid | COPE DFRC Rapid |
| :-------: | :-------------: | :---------: | :--------: | :-------------: |
|v0.5 (dev) |      ~3457      |      -      |     -      |        -        |
|   v0.4    |      ~3403      | 3264 +/- 11 | 3347 +/- 13|     ~3221       |
|   v0.3    |      ~3259      | 3126 +/- 8  | 3236 +/- 15|   3007 +/- 53   |
|   v0.2    |      ~2434      |      -      |     -      |        -        |
|   v0.1    |      ~1879      |      -      |     -      |        -        |

- CCRL 2+1 are based on STC progtests against various versions of Stash, or Midnight.
- COPE chess link: https://cope-chess.live/
Note that COPE ratings are subject to fluctuate. They merely reflect what the ratings are at the time they were updated.

### Board representation

Bergentruck uses [shakmaty crate](https://crates.io/crates/Shakmaty) for board representation and movegen, a library developed by Niklas Fiekas (niklasf) et al.

### Search
- Iterative deepening
- Negamax with Alpha-beta Pruning (fail-soft)
    - Mate distance pruning
    - General heuristics: Improving
    - Whole node pruning
        - Razoring
        - Reverse futility pruning (RFP)
        - Null move pruning (NMP)
    - Internal iterative reduction (IIR)
    - Probcut pruning
    - Move loop pruning
        - Late move pruning (LMP)
        - Static exchange evaluation (SEE) pruning
        - History pruning
    - Singular extensions
    - Principal variation search (PVS)
    - Late move reductions (LMR)
- Quiescence search (fail-soft)
    - SEE pruning
- Transposition table (with age, depth and flag based replacement scheme)

- Histories
    - Quiet moves history (bonus + malus)
    - 2-ply continuation history (conthist) (bonus + malus)
    - Pawn and non-pawn static evaluation correction history (corrhist)
    - All of the above + gravity

- Move ordering: 
    - Hash move
    - MVV-LVA 
    - SEE
    - Killer moves
    - Quiet moves: Quiet history + 2-ply conthist
    
- Time management: Hard and soft time management

### Evaluation

#### NNUE
As of v0.3 and later versions, Bergentruck uses an NNUE network trained on millions of self-play games, played at 5000 soft nodes on a self-hosted OpenBench instance. The network is then trained on [Bullet](https://github.com/jw1912/bullet).
Inference code is largely based on example code given in Bullet as well, with minor optimisation done with AVX2 SIMD.

You will find a list of `.bin` networks under src/nn/networks/. Here is a table to illustrate the difference between the networks:
|  Network Family  |  Notable Net* |     Architecture     | Engine Version |
| :--------------: | :-----------: | :------------------: | :------------: |
|       Roulx      |   Roulx IVb   | (768 -> 1024)x2 -> 1 |      v0.5      |
|       Roulx      |   Roulx III   | (768 -> 1024)x2 -> 1 |   v0.3, v0.4   |
|       King       |     King I    | (768 ->  512)x2 -> 1 |        -       |
|       Hathy      |    Hathy Ib   | (768 ->  256)x2 -> 1 |        -       |
|      Rudinn      |   Rudinn III  | (768 ->  128)x2 -> 1 |        -       |
|      Toriel      |   Toriel IV   | (768 ->   32)x2 -> 1 |        -       |

*Refers to either the strongest net in the family, or a net that was used in a given version release of the engine.

As the list grows bigger, weaker networks may be moved to another repository to reduce repo bloat. 
Yes, the networks are named after Deltarune characters. Very original, we know.

#### HCE
Older versions v0.1 and v0.2 use a hand-crafted evaluation (HCE) based on PesTO evaluation function. 
This legacy function is still present in the codebase.

#### Others?
In the future, there may be experiments with other neural net architectures or machine learning techniques. Stay tuned.

## Etymology

Bergentruck is a reference to Undertale / Deltarune, both games developed by Toby Fox et al. In Undertale, the soundtrack for Asgore's boss theme is Bergentrücking (German, lit. "King in the Mountain"), while in Deltarune there is a [popular meme](https://knowyourmeme.com/memes/asgore-running-over-dess) (animation + song) about Asgore running over December (Dess) Holiday with his truck. It is the combination of both of these references that lead to the culmination of the engine's name.

## Acknowledegments
- Niklas Fiekas (niklasf) et al. for [Shakmaty crate](https://crates.io/crates/Shakmaty)
- [DarkNeutrino](https://github.com/Haxk20), developer of [Quanticade](https://github.com/Quanticade/Quanticade), for providing extensive assistance with general engine development, and in particular NNUE development, as well as contributing hardware for Bergentruck OpenBench tests.
- All hardware contributors of Bergentruck's [OpenBench instance](https://openbench.mrkoko134.workers.dev/) for providing compute.
- Maintainers of Chess Programming Wiki (https://chessprogramming.org/).
- etc. (not meant to be an exhaustive list)

## Changelogs
v0.5 (dev): Add move picker. Simplify out killers. Add mate distance pruning. Tweak NMP, RFP, LMR.
v0.4: Add history maluses, history pruning, 2-ply conthist, SE, probcut, pawn and non-pawn corrhist. Tweak NMP, LMR, IIR. <br>
v0.3: Add improving heuristics and fix bugs. Add NNUE and iterated on nets. Add FRC / DFRC support (Chess960). <br>
v0.2: Bugfixes and added more search enhancements up to IIR and soft time management. <br>
v0.1: First release. Search progression up to NMP except aspiration windows.
