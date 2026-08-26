# Data acquisition and redistribution boundary

Raw datasets are not included in this candidate. Download them from the source projects and keep them under the ignored `data_raw/` directory.

The hashes below were already recorded in the Git-tracked 2026-07-10 review
archive identified in `SOURCE-SNAPSHOT.md`; they were not first calculated for
this candidate.

## MovieLens 25M

Source: <https://grouplens.org/datasets/movielens/25m/>

```bash
mkdir -p data_raw
curl -L --fail --retry 5 \
  -o data_raw/ml-25m.zip \
  https://files.grouplens.org/datasets/movielens/ml-25m.zip
unzip -q data_raw/ml-25m.zip -d data_raw
```

Expected file:

```text
data_raw/ml-25m/ratings.csv
```

Expected SHA-256:

```text
8b21cfb7eb1706b4ec0aac894368d90acf26ebdfb6aced3ebd4ad5bd1eb9c6aa  ml-25m.zip
9c85525758597dca76e8d98cebb9c13e018c2317b09a0878b6d383179526e385  ratings.csv
```

GroupLens permits research use subject to conditions in the dataset README and prohibits redistribution without separate permission. Obtain the dataset from GroupLens and follow its current terms.

## Amazon Reviews 2023

- Project page: <https://amazon-reviews-2023.github.io/>
- Dataset repository: <https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023>

```bash
mkdir -p data_raw/amazon-reviews-2023

curl -L --fail --retry 5 \
  -o data_raw/amazon-reviews-2023/Musical_Instruments_5core.csv \
  'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/benchmark/5core/rating_only/Musical_Instruments.csv?download=true'

curl -L --fail --retry 5 \
  -o data_raw/amazon-reviews-2023/Industrial_and_Scientific_5core.csv \
  'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/benchmark/5core/rating_only/Industrial_and_Scientific.csv?download=true'
```

Expected SHA-256:

```text
e68320657122371f11839c3be69de0d0543bacebb0b1ede26d645724df19f87e  Musical_Instruments_5core.csv
c0cb90d6c99f5c13a298565f02743588d590e2cfa4568dfb0bd88fec1a523bb6  Industrial_and_Scientific_5core.csv
```

The source project does not provide these files under a standard open-source license. Use them for research under the source project's current guidance and applicable law. Do not add the downloaded files to a public repository.

## Verify files

On macOS:

```bash
shasum -a 256 \
  data_raw/ml-25m.zip \
  data_raw/ml-25m/ratings.csv \
  data_raw/amazon-reviews-2023/Musical_Instruments_5core.csv \
  data_raw/amazon-reviews-2023/Industrial_and_Scientific_5core.csv
```

If a hash differs, first check whether the source file changed, the download is incomplete, or the wrong dataset variant was downloaded.
