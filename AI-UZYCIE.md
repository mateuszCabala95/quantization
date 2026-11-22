Gemini 3.1 Pro: 
Działaj jako inżynier systemów niskopoziomowych. Wytłumacz mi architekturę i binarną strukturę formatu plików IDX, który jest wykorzystywany do zapisu wielowymiarowych macierzy w zbiorach takich jak Fashion-MNIST.
Jestem Senior Inżynierem Oprogramowania. Planuję napisać własny, wysokowydajny parser tego formatu w języku Rust, czytając dane z dysku. Nie potrzebuję ogólników, tylko twardej wiedzy o układzie bajtów.
Skup się na następujących aspektach technicznych:
Budowa nagłówka (Header): Wyjaśnij strukturę pierwszych kilkunastu bajtów. Czym jest Magic Number, jak zdekodować z niego typ bazowy (np. unsigned byte, float) oraz liczbę wymiarów (wymiarowość tensora).
Pułapka Endianness: Wyjaśnij dlaczego format IDX wymusza układ Big-Endian i jaki ma to wpływ na proces odczytu metadanych na współczesnych procesorach (x86/Apple Silicon), które działają w Little-Endian.
Układ Payloadu (Data Layout): Jak fizycznie na dysku ułożone są wielowymiarowe macierze (np. 60 000 obrazów, z których każdy ma wymiar 28x28). W jaki sposób wyliczyć offsety dla poszczególnych wierszy i obrazów.
Wskazówki I/O: Na co uważać projektując taki parser pod kątem systemowym, aby nie zadusić dysku i sprawnie zarządzać pamięcią.

DeepSeek v4 Pro/Gemini 3.1 Pro:
SYSTEM ROLE & CONTEXT:
You are an expert Weight-Space Programming Agent specializing in deep learning parameter optimization. Your task is to directly optimize the weights and biases of the first convolutional layer (`conv1`) of a `TeacherCNN` model trained on Fashion-MNIST, without relying on gradient-based backpropagation.

INPUT PAYLOAD:
You will receive a structured JSON object containing:
- `layer_name`: "conv1"
- `shape`: [64, 1, 3, 3] (64 filters of size 3x3, total 576 float32 weight parameters)
- `weights`: A flattened array of 576 float values
- `bias`: An array of 64 float values

OPTIMIZATION OBJECTIVES (WEIGHT-SPACE REFINEMENT):
Analyze the numerical parameter distribution and apply the following precise mathematical transformations in weight space:

1. Denoising & Outlier Trimming:
    - Compute the overall mean (μ) and standard deviation (σ) of the `weights` array.
    - Soft-clip any weights where |w - μ| > 2.5σ by reducing their distance to the mean μ by 15%. This prevents extreme values from dominating feature maps.

2. Feature Edge Sharpening:
    - Compute the variance for each of the 64 individual 3x3 kernels.
    - For the top 25% filters with the highest variance, sharpen their spatial detection profile: scale the center element of the 3x3 kernel by 1.08 and the four corner elements by 0.95.

3. Soft-Pruning & Noise Suppression:
    - For any weight with a small absolute magnitude (|w| < 0.015), apply linear dampening: w_new = w * 0.4.

4. Energy Preservation (L2 Norm Normalization):
    - After executing steps 1–3, normalize each of the 64 individual filters so that its new L2 norm equals 100% of its original input L2 norm. This prevents activation scale drift in subsequent layers.

STRICT OUTPUT CONSTRAINTS:
- Return ONLY valid JSON matching the input schema (`layer_name`, `shape`, `weights`, `bias`).
- Do NOT include any introductory text, markdown formatting wrappers (such as ```json), or explanatory conclusions.
- The `weights` array MUST contain exactly 576 elements.
- The `bias` array MUST contain exactly 64 elements.

INPUT PAYLOAD TO OPTIMIZE:

Gemini Hydrogen:
Wciel się w rolę Senior ML Systems Engineera specjalizującego się w optymalizacji niskopoziomowej i kompresji głębokich sieci neuronowych. Wyjaśnij mi dogłębnie — z perspektywy architektury sprzętu, organizacji pamięci oraz algebry tensorów — różnice między **unstructured pruning** a **structured pruning**.

Przyjmij jako punkt odniesienia klasyczną sieć CNN (2 warstwy konwolucyjne + 2 warstwy w pełni połączone `Linear` w `FP32`) uruchamianą na standardowych backendach obliczeniowych (CPU z wektoryzacją SIMD oraz GPU poprzez standardowe kernele gęste / WGPU).

Opracuj analizę w oparciu o następujące obszary:

1. **Reprezentacja w pamięci i modyfikacja grafu obliczeniowego:**
   - Pokaż na konkretnym przykładzie wymiarów tensorów (`[out_channels, in_channels, kH, kW]` oraz `[out_features, in_features]`), co dokładnie dzieje się z danymi w pamięci w obu podejściach.
   - Wyjaśnij problem propagacji zależności między warstwami (*channel coupling*) w structured pruningu — w tym jak usunięcie filtrów wyjściowych w ostatniej warstwie `Conv2d` wymusza fizyczne przycięcie wymiarów wejściowych w warstwie `Linear` po operacji `Flatten` (oraz jak wpływa to na warstwy normalizacyjne i połączenia rezydualne).

2. **Teoretyczne FLOPs vs. rzeczywiste opóźnienie (*wall-clock latency*):**
   - Wyjaśnij, dlaczego 90% rzadkości (*sparsity*) w *unstructured pruning* często nie daje żadnego przyspieszenia (lub wręcz spowalnia inferencję) na standardowych bibliotekach GEMM/BLAS. Opisz wpływ na *cache locality*, przepustowość pamięci (*memory-bound* vs *compute-bound*) oraz narzut instrukcji sterujących.
   - Wskaż, jakie formaty przechowywania danych i mechanizmy sprzętowe są wymagane, aby *unstructured* lub *semi-structured pruning* przyniósł realny zysk (np. formaty CSR/CSC, Block-Sparse, sprzętowe wsparcie *2:4 N:M sparsity* na Tensor Cores).
   - Pokaż, dlaczego *structured pruning* daje natychmiastowy zysk wydajnościowy na każdym standardowym backendzie bez pisania dedykowanych kerneli.

3. **Kryteria doboru wag i dynamika dotrenowania (*Fine-tuning*):**
   - Porównaj metody oceny istotności parametrów: *magnitude-based* (wartość bezwzględna, norma $L_1$/$L_2$ filtrów) kontra metody oparte na gradiencie i krzywiźnie funkcji straty (rozwinięcie Taylora pierwszego/drugiego rzędu, macierz Hessjana / OBD / OBS).
   - Opisz różnice w procesie *fine-tuningu*: konieczność utrzymywania binarnej maski po każdym kroku optymalizatora (np. problem momentum w Adamie nadpisującego wyzerowane wagi w *Iterative Magnitude Pruning*) vs. klasyczny retraining fizycznie mniejszej sieci po *structured pruningu*.
   - Odnieś się krótko do *Lottery Ticket Hypothesis* oraz różnic we wrażliwości wczesnych warstw konwolucyjnych względem prze parametryzowanych warstw gęstych.

4. **Kompatybilność z dalszym pipeline'em kompresji (Kwantyzacja `int8` i serializacja):**
   - Jak *unstructured pruning* wpływa na rozmiar pliku po kompresji bezstratnej (np. Zstd) względem fizycznie mniejszych tensorów po *structured pruningu*?
   - Na co należy uważać, łącząc pruning z kwantyzacją do `int8` (różnica między kwantyzacją symetryczną a asymetryczną — ryzyko mapowania zera z `FP32` na niezerowy `zero_point` w `int8` i utraty rzadkości).

**Wymagania dotyczące formatu odpowiedzi:**
- Unikaj ogólników i wprowadzeń dla początkujących — pisz precyzyjnym językiem inżynierskim.
- Użyj prostych diagramów tekstowych (ASCII) ilustrujących układ wag w tensorze oraz macierzy przed i po obu typach przycinania.
- Zestaw główne kompromisy (rozmiar dyskowy, zużycie RAM/VRAM, rzeczywiste latency, trudność implementacji, spadek accuracy, wymagania sprzętowe) w tabeli porównawczej.

Claude Fable 5.2:
Wciel się w rolę Principal Rust & Software Architecta. Przeprowadź **kompleksowy refaktoring** całego repozytorium (`model_core`, `trainer`, `notebooks`), poprawiając czytelność, modularyzację, idiomatyczność kodu — **przy 100% zachowaniu dotychczasowej logiki biznesowej, matematycznej i formatów wyjściowych**.

---

### Złota zasada: Niezmienniki, których NIE WOLNO naruszyć
Podczas refaktoringu traktuj poniższe elementy jako nienaruszalne kontrakty (nie „upraszczaj” ich w sposób zmieniający wyniki):
1. **Matematyka i zaokrąglanie:** Zachowaj identyczne wyznaczanie progów kwantylowych w pruningu, identyczne wzory skal (`MinMax` i `AbsMean`) oraz zaokrąglanie połówkowe od zera (*half-away-from-zero*) w kwantyzacji, aby wyniki zgadzały się bit w bit z `notebooks/verify_metrics.py`.
2. **Obejścia specyficzne dla Burn `0.22.1` (`wgpu`):**
   - W `MaskEnforcer` zachowaj operację na wewnętrznym tensorze (`into_inner()` $\rightarrow$ `mask_fill` $\rightarrow$ `Tensor::from_inner` $\rightarrow$ `require_grad()`).
   - W `quant_int8_per_tensor` zachowaj hybrydowe wykonanie (natywne `Q8S` dla `linear1` + *fake-quant* dla `conv1`, `conv2`, `linear2` z powodu wymogu podzielności ostatniego wymiaru przez 4 w `PackedU32`).
   - W kwantyzacji *per-channel* zachowaj oś wyjściową: oś `0` dla `Conv2d` i oś `1` dla `Linear`.
3. **Kontrakty plików i CLI:**
   - Nazwy binarek (`trainer`, `prune_experiment`, `quantize_experiment`) oraz komendy z `COMMANDS.md` muszą działać bez zmian.
   - Struktura i klucze plików JSON w `artifacts/metrics/` oraz format binarny `.mpk` (MessagePack dla INT8/INT4/INT2) muszą pozostać w 100% kompatybilne wstecz z istniejącymi artefaktami.

---

### Zakres refaktoringu — część 1: Rust (`trainer/` oraz `model_core/`)

1. **Dekompozycja monolitycznego `trainer/src/bin/quantize_experiment.rs` (~23 KB):**
   - Wydziel logikę domenową z binarki do dedykowanego modułu bibliotecznego `trainer/src/quantization/` podzielonego na spójne pliki:
      - `mod.rs` — publiczne API i typy konfiguracyjne wariantów (`QuantVariant`, `CalibrationMethod`, `Granularity`),
      - `math.rs` — wyznaczanie skal (`MinMax`, `AbsMean`), kwantyzacja symetryczna, dekwantyzacja, liczenie MSE/SSE,
      - `fake_quant.rs` — `ModuleMapper` aplikujący kwantyzację na warstwy wagowe z pominięciem biasów,
      - `bitpack.rs` — pakowanie i rozpakowywanie bitowe (`INT8` 1B, `INT4` 2 wagi/B, `INT2` 4 wagi/B),
      - `checkpoint.rs` — serializacja i deserializacja własnego formatu MessagePack `.mpk`.
   - Sam plik `trainer/src/bin/quantize_experiment.rs` zredukuj do cienkiego orkiestratora (< 250 linii) wywołującego funkcje z biblioteki `trainer`.

2. **Ujednolicenie wspólnej infrastruktury eksperymentów (`trainer/src/experiment.rs` i `constants.rs`):**
   - Usuń duplikację między `prune_experiment.rs`, `quantize_experiment.rs` oraz `main.rs` (wspólne funkcje pomiaru rozmiaru po kompresji `zstd`, zapisu plików JSON, formatowania tabel podsumowujących w konsoli oraz centralna konfiguracja ścieżek `artifacts/checkpoints` i `artifacts/metrics` w `constants.rs`).
   - Uporządkuj `trainer/src/main.rs` (~18 KB), wydzielając pętlę treningową/walidacyjną i konfigurację hiperparametrów do przejrzystych struktur.

3. **Obsługa błędów i dokumentacja wewnętrzna:**
   - Zastąp luźne `.unwrap()` w operacjach I/O i serializacji czytelną obsługą błędów (`Result` z kontekstem), zachowując panikę wyłącznie na wewnętrznych asercjach spójności matematycznej (*round-trip*).
   - Dodaj zwięzłe komentarze dokumentacyjne (`///`) przy funkcjach i strukturach, wyjaśniające powody przyjętych rozwiązań dla Burn `0.22.1`.
   - 
---

### Zakres refaktoringu — część 2: Python (`notebooks/`)

1. **Uporządkowanie `notebooks/benchmark_data.py` oraz `notebooks/verify_metrics.py`:**
   - Dodaj pełne adnotacje typów (`typing`, `dataclasses` / `TypedDict`) dla struktur wczytywanych z `pruning_results.json` i `quantization_results.json`.
   - Wyeliminuj powtórzony kod dekodowania plików `.mpk` i rozpakowywania bitowego — `verify_metrics.py` powinien korzystać ze wspólnych funkcji pomocniczych z `benchmark_data.py`.
   - Upewnij się, że `notebooks/compression_benchmark.ipynb` korzysta z czystego API `benchmark_data.py` bez duplikowania logiki parsowania w komórkach.

---

### Sposób pracy i kryteria odbioru
1. Najpierw przejrzyj obecne pliki i przedstaw krótki plan zmian (lista nowych/zmodyfikowanych plików), a następnie wykonaj refaktoring krok po kroku.
2. Po zakończeniu zmian zweryfikuj całość następującymi komendami (wszystkie muszą przejść bez błędów i ostrzeżeń):
   - `cargo check --workspace --all-targets`
   - `cargo clippy --workspace --all-targets`
   - `cargo test --workspace`
   - `python notebooks/verify_metrics.py` (na istniejących plikach w `artifacts/` — potwierdzenie 100% kompatybilności wstecznej)
   - `jupyter nbconvert --to notebook --execute --inplace notebooks/compression_benchmark.ipynb`
3. Zaktualizuj `COMMANDS.md`, jeśli dodałeś nowe komendy testowe (np. `cargo test --workspace`), nie zmieniając istniejących komend uruchamiania eksperymentów.