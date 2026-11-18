Gemini 3.1 Pro: 
Działaj jako inżynier systemów niskopoziomowych. Wytłumacz mi architekturę i binarną strukturę formatu plików IDX, który jest wykorzystywany do zapisu wielowymiarowych macierzy w zbiorach takich jak Fashion-MNIST.
Jestem Senior Inżynierem Oprogramowania. Planuję napisać własny, wysokowydajny parser tego formatu w języku Rust, czytając dane z dysku. Nie potrzebuję ogólników, tylko twardej wiedzy o układzie bajtów.
Skup się na następujących aspektach technicznych:
Budowa nagłówka (Header): Wyjaśnij strukturę pierwszych kilkunastu bajtów. Czym jest Magic Number, jak zdekodować z niego typ bazowy (np. unsigned byte, float) oraz liczbę wymiarów (wymiarowość tensora).
Pułapka Endianness: Wyjaśnij dlaczego format IDX wymusza układ Big-Endian i jaki ma to wpływ na proces odczytu metadanych na współczesnych procesorach (x86/Apple Silicon), które działają w Little-Endian.
Układ Payloadu (Data Layout): Jak fizycznie na dysku ułożone są wielowymiarowe macierze (np. 60 000 obrazów, z których każdy ma wymiar 28x28). W jaki sposób wyliczyć offsety dla poszczególnych wierszy i obrazów.
Wskazówki I/O: Na co uważać projektując taki parser pod kątem systemowym, aby nie zadusić dysku i sprawnie zarządzać pamięcią.

DeepSeek v4 Pro:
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
