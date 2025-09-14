# SCDTour
 - Datasets:
   - [WordEmbeddingsBenchmark](https://github.com/kudkudak/word-embeddings-benchmarks)
   - [SemEval-2020 Task 1](https://www.ims.uni-stuttgart.de/en/research/resources/corpora/sem-eval-ulscd/)
 - Pre-trained Models:
   - [GloVe 6B](https://nlp.stanford.edu/projects/glove/)
   - [LLama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
   - [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
   - [Gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it)
 - Hyperparameter Search:
   - [LSCDetection](https://github.com/Garrafao/LSCDetection)

## Setup
use Dockerfile and 
```
bash setup.sh
```

## Experiment
SGNS model w/ the optimal hyperparameter is obtained from `LSCDetection` 

calculate change-specific weight
```
cd ./src
python3 calculate_weights.py scd \
	--gold_path /path/to/graded.txt \
    --stat_path_t1 /path/to/sgns_t1.txt \
	--stat_path_t2 /path/to/sgns_t2.txt
```

apply scdtour
```
python3 main.py \
	--solver_path /path/to/lkh \
	--computed_weight_path /path/to/calculated_weight.npy \
	--axis2vec_path /path/to/axis2vec.npy \
    --alpha [0.00, 0.25, 0.50, 0.75, 1.00]
```

dimension reduction
```
python3 scdtour_dimred.py \
	--decomposed_wordvec_path /path/to/ica/transformed/sgns_t1_t2.npy \
    --tour_result_path /path/to/result/of/tour.npy
```

evaluation	
```
python3 scdtour_evaluate.py \
	--decomposed_wordvec_path /path/to/ica/transformed/sgns_t1_t2.npy \
	--word2id_path /path/to/word2id.pkl \
	--gold_path /path/to/graded.tsv
```

analysis (results are stored in `./results`
```
python3 analyse_axes_sgns.py \
	--decomposed_wordvec_path /path/to/ica/transformed/sgns_t1_t2.npy \
	--word2id_path /path/to/word2id.pkl \
	--target_path /path/to/target.txt
```
