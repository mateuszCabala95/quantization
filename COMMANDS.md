# Przydatne komendy

Uruchamiaj polecenia z katalogu głównego repozytorium.

## Sprawdzenie i kompilacja

```powershell
cargo check --workspace
cargo build --release --workspace
```

## Trening TeacherCNN

Trening zapisuje model do `artifacts/fashion_mnist_guide/teacher_model.bpk`
oraz eksportuje `fc2_input.json`.

```powershell
cargo run --release --bin trainer
```

## Ewaluacja istniejącego TeacherCNN

Flaga nazywa się `--eval-only` (nie `--evolve-only`). Nie uruchamia treningu
i porównuje model bazowy z wersją po modyfikacji `fc2`.

```powershell
cargo run --release --bin trainer -- --eval-only
```

Wymagane pliki:

```text
artifacts/fashion_mnist_guide/teacher_model.bpk
artifacts/fashion_mnist_guide/fc2_llm_optimized.json
```

## Trening StudentCNN

Uruchom trening mniejszego modelu `StudentCNN` poleceniem:

```powershell
cargo run --release --bin trainer -- --train-student
```

Model zostanie zapisany jako:

```text
artifacts/fashion_mnist_guide/student_model.bpk
```

Po treningu `student_training` zawiera wyłącznie końcową macierz pomyłek:

```text
artifacts/fashion_mnist_guide/student_training/confusion_matrix.csv
```

Logi pośrednich epok są zapisywane tymczasowo i usuwane po zakończeniu treningu.

## Porównanie dowolnego modelu i payloadu wag

Przykład dla TeacherCNN i zoptymalizowanego `fc2`:

```powershell
cargo run --release --bin trainer -- --compare `
  --model ".\artifacts\fashion_mnist_guide\teacher_model.bpk" `
  --weights ".\artifacts\fashion_mnist_guide\fc2_llm_optimized.json"
```

## Eksport warstwy do JSON

```powershell
cargo run --release --bin trainer -- `
  --export-layer fc2 `
  --output ".\artifacts\fashion_mnist_guide\fc2_input.json"
```

Obsługiwane nazwy warstw to `conv1`, `conv2`, `linear1`, `linear2` oraz `fc2`.

## Global unstructured pruning

Uruchom serię pruningów `50%`, `75%`, `85%`, `90%` i `95%`
z one-shot ewaluacją i fine-tuningiem:

```powershell
cargo run --release --bin prune_experiment
```

Wyniki zostaną zapisane w:

```text
artifacts/metrics/pruning_results.json
artifacts/metrics/pruning_weight_distributions.json
artifacts/checkpoints/pruned_50_ft.mpk
artifacts/checkpoints/pruned_75_ft.mpk
artifacts/checkpoints/pruned_85_ft.mpk
artifacts/checkpoints/pruned_90_ft.mpk
artifacts/checkpoints/pruned_95_ft.mpk
```

## Log eksperymentów

Wyniki `TeacherCNN` i `StudentCNN` są dopisywane do:

```text
artifacts/fashion_mnist_guide/experiments_log.csv
```

Plik zawiera m.in. etap, model, metodę, accuracy, loss, czas ewaluacji
oraz rozmiar artefaktu modelu.

## Weryfikacja po zmianach w kodzie

Kompilacja wszystkich celów (biblioteki, binarki, testy), lint i testy
jednostkowe. Testy nie wymagają GPU ani danych Fashion-MNIST; test zgodności
wstecznej checkpointów `.mpk` czyta pliki z `artifacts/checkpoints`, jeśli
istnieją, i jest pomijany, gdy ich nie ma.

```powershell
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets
cargo test --workspace
```

Spójność istniejących artefaktów z `artifacts/metrics` i `artifacts/checkpoints`
(wymaga środowiska z `notebooks/requirements.txt`; kod wyjścia `1`, gdy
którakolwiek kontrola się nie powiedzie):

```powershell
python notebooks/verify_metrics.py
```

Ponowne wykonanie notebooka z wykresami i tabelami:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/compression_benchmark.ipynb
```
