# Materiały do prezentacji

## Meeting 1 — augmentacja klasyczna

**Cel:** porównać rzeczywiste zdjęcia, oversampling i offline augmentation.

**Transformacje**

- Losowy crop: 85–98% obrazu.
- Skalowanie do 256×256.
- Obrót: od −15° do +15°.
- Odbicie poziome.
- Jasność i kontrast: 0,85–1,15.
- Dopełnienie odbiciem przy obracaniu.

**Wyniki testowe**

| Warunek | Mau recall | Macro-F1 |
|---|---:|---:|
| Tylko zdjęcia rzeczywiste | 67,78% ± 6,94 | 84,25% ± 2,21 |
| Oversampling | 72,22% ± 8,39 | 84,83% ± 2,39 |
| Augmentacja offline | **78,89% ± 1,92** | **85,95% ± 1,54** |

**Wniosek**

- Augmentacja poprawia średni Mau recall o **6,67 punktu procentowego** względem oversampling.
- Macro-F1 rośnie o **1,13 punktu procentowego**.
- Augmentacja jest prostsza i tańsza niż generowanie dyfuzyjne.

**Przykłady augmentacji**

![Przykłady klasycznej augmentacji](/C:/Users/user/Documents/synt_dane/pets_project/results/augmentation_examples.jpg)

## Meeting 2 — text-to-image

**Wspólna pula**

- Stable Diffusion 1.5.
- DPM-Solver.
- 30 kroków i guidance 7,5 jako baza.
- 110 prób na pulę.
- 55 obrazów używanych w treningu.

**Warianty**

| Pula | Zmieniony parametr |
|---|---|
| Base | 30 kroków, guidance 7,5 |
| Guidance 2 | guidance 2,0 |
| Guidance 15 | guidance 15,0 |
| 10 kroków | 10 kroków |

**Prompt**

> „Photorealistic photograph of a single Egyptian Mau cat with a short silver spotted coat and green eyes, natural proportions, soft daylight.”

**Prompt negatywny**

> „illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs”

### Wynik — guidance

**Walidacja**

| Warunek | Mau recall | Macro-F1 |
|---|---:|---:|
| Base, guidance 7,5 | 70,00% ± 10,61 | 86,59% ± 1,76 |
| Guidance 2,0 | **87,00% ± 5,70** | **87,93% ± 1,03** |
| Guidance 15,0 | 66,00% ± 12,94 | 85,78% ± 1,95 |

**Różnice względem bazy**

| Porównanie | Δ Mau recall | Δ Macro-F1 |
|---|---:|---:|
| Guidance 2 vs base | **+17 pkt proc.** | **+1,34 pkt proc.** |
| Guidance 15 vs base | −4 pkt proc. | −0,81 pkt proc. |

**Interpretacja**

- Niskie guidance 2,0 zwiększyło zgodność z prostym promptem.
- Wysokie guidance 15,0 pogorszyło oba wyniki.
- Guidance to istotny, ale nie monotoniczny parametr.

### Wynik testowy — guidance 2,0

| Warunek | Mau recall | Macro-F1 |
|---|---:|---:|
| Dopasowany baseline | 62,67% ± 9,25 | 84,13% ± 1,59 |
| m2-guidance-2 | **83,33% ± 4,08** | **86,81% ± 1,19** |

**Przyrost**

- Recall: **+20,66 punktu procentowego**.
- Macro-F1: **+2,67 punktu procentowego**.

**Ograniczenie wizualne**

- Niektóre zdjęcia mają pręgowany zamiast cętkowanego wzór.
- Część twarzy i kadru jest zniekształcona.
- Status „ok” nie oznacza poprawnego przykładu klasy.

**Wybrana contact-sheet — guidance 2,0**

![Contact-sheet Meeting 2, guidance 2](/C:/Users/user/Documents/synt_dane/pets_project/data/pools/m2-guidance-2/contact-sheet.jpg)

## Meeting 3 — img2img i IP-Adapter

**Prompt**

> „Photorealistic photograph of a single Egyptian Mau cat, short silver spotted coat, green eyes, natural proportions, realistic fur, soft natural light.”

**Prompt negatywny**

> „illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs”

**img2img — strength**

| Strength | Mau recall | Macro-F1 |
|---:|---:|---:|
| 0,3 | 77,00% | 86,06% |
| 0,5 | 76,00% | 86,20% |
| 0,7 | 77,00% | 86,57% |
| 0,9 | **78,00%** | 86,31% |

**Najważniejsza obserwacja:** strength 0,7 dał najwyższy Macro-F1, ale strength 0,9 dał najwyższy recall.

**IP-Adapter — skala**

| Skala | Mau recall | Macro-F1 |
|---:|---:|---:|
| 0,3 | 74,00% | 85,82% |
| 0,5 | 76,00% | 86,07% |
| 0,7 | **78,00%** | **86,31%** |
| 1,0 | 72,00% | 85,51% |

**Wniosek:** skala 0,7 była lepsza niż 1,0; zbyt silne warunkowanie pogorszyło wynik.

**Wybrane contact-sheets Meeting 3**

![Contact-sheet img2img strength 0.3](/C:/Users/user/Documents/synt_dane/pets_project/data/pools/m3-img2img-strength-0.3/contact-sheet.jpg)

![Contact-sheet IP-Adapter scale 0.7](/C:/Users/user/Documents/synt_dane/pets_project/data/pools/m3-ip-adapter-scale-0.7/contact-sheet.jpg)

## Meeting 4 — inpainting i outpainting

**Inpainting — jeden prompt**

> „Photorealistic photograph of the same Egyptian Mau cat with its short silver spotted coat and green eyes, in a calm modern living room with a beige sofa and soft natural window light. Realistic home interior.”

**Inpainting — alternatywne otoczenia**

- Ciche wnętrze z rośliną i kanapą.
- Kot przy oknie z naturalnym światłem i rośliną.
- Ogród z zielenią i soft daylight.

**Outpainting**

> „Photorealistic photograph of the same Egyptian Mau cat with a short silver spotted coat and green eyes. Seamlessly extend the existing photo with a believable quiet home setting, natural light and realistic detail.”

**Prompt negatywny**

> „illustration, painting, cartoon, text, watermark, extra animal, duplicate cat, deformed animal, extra limbs, frame, collage”

### Wynik Meeting 4

**Walidacja**

| Warunek | Mau recall | Macro-F1 |
|---|---:|---:|
| Baseline | 62,00% | 84,83% |
| Inpaint — jeden prompt | 66,00% | 84,80% |
| Inpaint — wiele promptów | 66,00% | **84,91%** |
| Outpaint 1,5× | 70,00% | 85,48% |
| Outpaint 2,0× | **70,00%** | **85,61%** |

**Zmiany parametrów**

- Inpaint: wiele promptów nie zwiększa recall, ale daje +0,11 punktu proc. macro-F1 względem jednego promptu.
- Outpaint: 2,0× nie zwiększa recall względem 1,5×, ale daje +0,13 punktu proc. macro-F1.

**Obserwacje wizualne**

- Inpainting może dodawać ramę lub ozdobne tło.
- Outpainting produkuje sztucznie dopasowane kadry.
- Zmiana tła jest mniej ryzykowna niż zmiana kota, ale nadal nie gwarantuje użyteczności treningowej.

**Wybrane contact-sheets Meeting 4**

![Contact-sheet inpainting, wiele promptów](/C:/Users/user/Documents/synt_dane/pets_project/data/pools/m4-inpaint-multiple/contact-sheet.jpg)

![Contact-sheet outpainting 2.0](/C:/Users/user/Documents/synt_dane/pets_project/data/pools/m4-outpaint-2.0/contact-sheet.jpg)

## Porównanie wszystkich wyników testowych

| Meeting i metoda | Mau recall | Macro-F1 |
|---|---:|---:|
| M1 — rzeczywiste zdjęcia | 67,78% ± 6,94 | 84,25% ± 2,21 |
| M1 — oversampling | 72,22% ± 8,39 | 84,83% ± 2,39 |
| M1 — augmentacja offline | 78,89% ± 1,92 | 85,95% ± 1,54 |
| M2 — text-to-image, guidance 2 | **83,33% ± 4,08** | **86,81% ± 1,19** |
| M3 — img2img 0,3 | 71,33% ± 12,61 | 84,70% ± 1,79 |
| M3 — IP-Adapter 0,7 | 69,33% ± 10,11 | 84,28% ± 1,32 |
| M4 — inpaint, wiele promptów | 66,67% ± 13,94 | 84,00% ± 1,61 |
| M4 — outpaint 2,0× | 65,33% ± 9,01 | 83,70% ± 1,34 |

**Najwyższy wynik:** M2 text-to-image z guidance 2,0.

## Ograniczone wnioski

- Augmentacja klasyczna jest prostszą i tańszą metodą bazową.
- Guidance 2,0 był najlepszym sprawdzonym wariantem text-to-image.
- M3 i M4 mają mniej jednoznaczny przyrost metryk.
- Wyniki należy interpretować z uwzględnieniem jakości obrazów i sposobu ewaluacji.
