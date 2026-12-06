# Wyniki: augmentacja Egyptian Mau

Raport z rzeczywiście wykonanych 9 przebiegów (3 metody × 3 losowe podziały). Zamrożony ResNet-18 ImageNet + regresja logistyczna. Data wykonania: 18.10.2026. Pełne szczegóły i ograniczenia w `protocol.md`.

## Wyniki testowe każdego przebiegu

Wszystkie wartości w tabelach poniżej podano w procentach. Każdy test obejmuje 240 obrazów, w tym 30 Egyptian Mau.

| Iteracja | Metoda | Recall Mau | Macro-F1 | Accuracy | Precision Mau | F1 Mau |
|---|---|---:|---:|---:|---:|---:|
| 1 | Bazowy | 70,00 | 84,67 | 84,58 | 87,50 | 77,78 |
| 1 | Oversampling | 73,33 | 85,09 | 85,00 | 88,00 | 80,00 |
| 1 | Augmentacja | 80,00 | 85,97 | 85,83 | 85,71 | 82,76 |
| 2 | Bazowy | 60,00 | 81,86 | 81,67 | 94,74 | 73,47 |
| 2 | Oversampling | 63,33 | 82,31 | 82,08 | 95,00 | 76,00 |
| 2 | Augmentacja | 76,67 | 84,41 | 84,17 | 95,83 | 85,19 |
| 3 | Bazowy | 73,33 | 86,22 | 86,25 | 84,62 | 78,57 |
| 3 | Oversampling | 80,00 | 87,08 | 87,08 | 85,71 | 82,76 |
| 3 | Augmentacja | 80,00 | 87,48 | 87,50 | 85,71 | 82,76 |

## Średnia ± odchylenie standardowe

Odchylenie standardowe próby (ddof=1), n=3; nie jest to przedział ufności.

| Metoda | Recall Mau | Macro-F1 | Accuracy |
|---|---:|---:|---:|
| Bazowy | 67,78 ± 6,94 | 84,25 ± 2,21 | 84,17 ± 2,32 |
| Oversampling | 72,22 ± 8,39 | 84,83 ± 2,39 | 84,72 ± 2,51 |
| Augmentacja | 78,89 ± 1,92 | 85,95 ± 1,54 | 85,83 ± 1,67 |

## Porównania sparowane

Różnice w punktach procentowych, liczone wewnątrz każdej iteracji. Dodatnia wartość oznacza poprawę.

| Porównanie | Δ recall: iteracje 1 / 2 / 3 | Średnia Δ recall | Średnia Δ macro-F1 |
|---|---:|---:|---:|
| Oversampling − Bazowy | 3,33 / 3,33 / 6,67 | 4,44 | 0,58 |
| Augmentacja − Bazowy | 10,00 / 16,67 / 6,67 | 11,11 | 1,70 |
| Augmentacja − Oversampling | 6,67 / 13,33 / 0,00 | 6,67 | 1,13 |

## Interpretacja

Względem wariantu bazowego augmentacja zmieniła średni recall Egyptian Mau o 11,11 p.p. i macro-F1 o 1,70 p.p. Recall wzrósł w 3 z 3 iteracji, pozostał bez zmian w 0, a spadł w 0.

W porównaniu z samym powielaniem zdjęć różnica średniego recall wyniosła 6,67 p.p. na rzecz augmentacji (wartość ujemna oznacza przewagę oversamplingu). To porównanie rozdziela efekt większej liczby obserwacji od efektu zmiany ich wyglądu. Budżet i źródła dodatkowych obserwacji są identyczne.

Eksperyment pokazuje, że w tym ustawieniu augmentacja może poprawić średnią wykrywalność niedoreprezentowanej klasy. Nie oznacza to gwarancji poprawy przy innym podziale, transformacjach lub klasyfikatorze.

Spełnienie celu wymaga również kontroli jakości globalnej. Średnie macro-F1 nie spadło względem bazowego.

## Walidacja i ograniczenia

Walidacja została oceniona dla każdego modelu i zapisana osobno. Nie służyła do zmieniania C ani do dobierania transformacji: parametry ustalono z góry. Testu nie wykorzystano do strojenia.

Jedna poprawnie sklasyfikowana fotografia Egyptian Mau to 3,33 p.p. recall. Przy 30 przykładach tej klasy i trzech nakładających się losowych podziałach oszacowania są niestabilne. Nie przedstawiamy testu istotności ani mocnych wniosków populacyjnych. Odchylenie między iteracjami opisuje wrażliwość na podział, a nie niezależne powtórzenia na nowych populacjach.

Kontrole wykazały rozłączność oryginałów i rodziców augmentacji wewnątrz każdego podziału. Nie eliminowano podobnych, ale nieidentycznych zdjęć ani tożsamości tych samych zwierząt. Użyto tylko jednej architektury i klasycznej augmentacji; nie wykonano eksperymentu dyfuzyjnego ani porównania z EfficientNet-B0.

## Pliki dowodowe

`results/metrics.csv` zawiera wszystkie wyniki testowe i walidacyjne, `results/summary.csv` agregaty. Katalogi każdego przebiegu zawierają pełne raporty ośmiu klas, macierze pomyłek, predykcje z prawdopodobieństwami, listę obserwacji treningowych i parametry klasyfikatora. `results/leakage_check.json` oraz `class_counts.csv` dokumentują kontrole.

![Wyniki testowe](results/comparison.png)

Przykłady: oryginały u góry, augmentacje poniżej.

![Przykłady augmentacji](results/augmentation_examples.jpg)

Źródła, licencja i protokół: `protocol.md` oraz `DATA_LICENSE.md`.

## Autor: Wiktor Wdowczyk

## Meeting 2: status realizacji

### Zakres wykonania

Przygotowano 910 oryginalnych zdjęć i istniejący cache cech; niezależny audyt Meeting 1 zakończył się sukcesem. Dla Meeting 2 wygenerowano pule Stable Diffusion 1.5 na GPU w Colabie. Następnie lokalnie wyekstrahowano cechy ResNet-18, wykonano pięć sparowanych przebiegów walidacyjnych dla każdej puli i przeprowadzono test wyłącznie dla puli wybranej na podstawie walidacji.

| Pula | Zapisane próby | Użyteczne obrazy | Błędy | Safety block | Stan |
|---|---:|---:|---:|---:|---|
| `m2-base` | 110 | 110 | 0 | 0 | kompletna |
| `m2-guidance-2` | 110 | 109 | 0 | 1 | kompletna; 109 obrazów dopuszczonych do użycia |
| `m2-guidance-15` | 110 | 110 | 0 | 0 | kompletna |
| `m2-steps-10` | 110 | 110 | 0 | 0 | kompletna |

Łącznie: 440 prób, 439 użytecznych obrazów, jeden safety block i zero błędów generowania. Obrazy, manifesty, ustawienia i kontaktówki znajdują się w `data/pools/` i są uwzględnione w repozytorium.

### Obserwacje wizualne

- Większość wygenerowanych obrazów jest istotnie zdeformowana albo zawiera poważnie uszkodzone cechy: zniekształcone pyski i oczy, nieprawidłową liczbę lub układ kończyn, zaburzone proporcje ciała, nienaturalne wzory sierści albo niepoprawne połączenia części ciała. W wielu przypadkach wada obejmuje centralny obiekt, a nie tylko drobny szczegół czy kadr, przez co obraz nie wygląda jak wiarygodna fotografia kota.
- Część próbek ma poprawniejszą sylwetkę lub rozpoznawalne umaszczenie Egyptian Mau, ale nie zmienia to ogólnie niskiej jakości wizualnej pul. Występują też koty pręgowane lub o niejednoznacznej rasie oraz ciasne kadry. Zgodność z promptem jest ograniczona; ocena wizualna jest jakościowa i wskazuje, że większość obrazów nie nadaje się do użycia jako realistyczne przykłady treningowe bez selekcji lub odfiltrowania.
- Kontaktówki: [baza](data/pools/m2-base/contact-sheet.jpg), [guidance 2](data/pools/m2-guidance-2/contact-sheet.jpg), [guidance 15](data/pools/m2-guidance-15/contact-sheet.jpg), [10 kroków](data/pools/m2-steps-10/contact-sheet.jpg).

### Wyniki modelu i ograniczenia

Klasyfikator pozostał zgodny z metodą tego repo: zamrożony ResNet-18 ImageNet i regresja logistyczna. Każda pula wnosi 55 obrazów do danego splitu; ewaluacja objęła pięć sparowanych seedów. Wyniki walidacji (średnia ± odchylenie standardowe):

| Warunek | Recall Egyptian Mau | Macro-F1 | Accuracy |
|---|---:|---:|---:|
| Baseline tylko na danych rzeczywistych | 69.00% ± 9.62% | 86.97% ± 1.79% | 87.00% ± 1.90% |
| `m2-base` | 70.00% ± 10.61% | 86.59% ± 1.76% | 86.62% ± 1.91% |
| `m2-guidance-2` | **87.00% ± 5.70%** | **87.93% ± 1.03%** | **88.00% ± 1.03%** |
| `m2-guidance-15` | 66.00% ± 12.94% | 85.78% ± 1.95% | 85.88% ± 2.10% |
| `m2-steps-10` | 73.00% ± 7.58% | 86.84% ± 1.50% | 86.88% ± 1.65% |

Na podstawie wyłącznie walidacji i kontaktówek wybrano `m2-guidance-2`: uzyskał najwyższy średni recall Mau i macro-F1. Jego pięć splitów testowych dało recall **83.33% ± 4.08%**, macro-F1 **86.81% ± 1.19%** i accuracy **86.75% ± 1.26%**. Sparowany baseline testowy osiągnął odpowiednio **62.67% ± 9.25%**, **84.13% ± 1.59%** i **84.17% ± 1.67%**. Test nie był użyty do wyboru puli.

To wynik eksperymentu na ustalonych splitach i z klasyfikatorem tego repozytorium; nie dowodzi ogólnej przewagi modeli ani nie jest bezpośrednio porównywalny z template'owym fine-tuningiem EfficientNet. W szczególności kontaktówki wskazują, że jakość poszczególnych syntetycznych zdjęć jest nierówna. Pełny raport, predykcje, metryki sparowane i wykresy pozostają w lokalnym, ignorowanym przez Git `results/meeting2/`. Protokół i jego ograniczenia opisuje [`protocol.md`](protocol.md).

## Meeting 3: status realizacji

### Zakres i ocena wizualna

Wygenerowano osiem pul po 60 prób, korzystając z tych samych 15 zdjęć Egyptian Mau z podziału treningowego. W każdej kontaktówce zestawiono oryginał i odpowiadający mu wygenerowany obraz. Poniższe oceny 1–10 są subiektywną oceną wizualną; nie są wynikiem klasyfikatora ani uśrednionym pomiarem jakości każdego obrazu.

| Tryb | Ustawienie | Ocena wizualna | Obserwacje |
|---|---:|---:|---|
| IP-Adapter | scale 0.3 | 4/10 | Nieco lepszy realizm i wiarygodność niż przy pozostałych skalach, ale pozy są inne niż w referencji i pozostają istotne deformacje. |
| IP-Adapter | scale 0.5 | 3/10 | Niski realizm, zmienione pozy i deformacje zwierząt. |
| IP-Adapter | scale 0.7 | 3/10 | Niski realizm, zmienione pozy i deformacje zwierząt. |
| IP-Adapter | scale 1.0 | 3/10 | Niski realizm, zmienione pozy i deformacje zwierząt. |
| img2img | strength 0.3 | 8/10 | Wiarygodne odwzorowania zachowujące układ oryginału; deformacje są rzadsze i mniej widoczne. Część obrazów jest bardzo podobna do źródła i różnice wymagają dokładnego oglądu. |
| img2img | strength 0.5 | 6/10 | Deformacje są częstsze i bardziej zauważalne niż przy strength 0.3. |
| img2img | strength 0.7 | 5/10 | Często nie zostaje zachowany układ oryginału; częstotliwość i nasilenie deformacji są porównywalne z strength 0.5. |
| img2img | strength 0.9 | 4/10 | W większości obrazów układ źródła nie jest zachowany, a istotne deformacje są częste. |

W tej ocenie najlepsza pula IP-Adapter (4/10) najwyżej remisuje z najsłabszą pulą img2img (4/10); ogólnie img2img wypada wyraźnie lepiej. Mniejsza siła img2img lepiej zachowuje pozę i kompozycję, lecz może tworzyć obrazy zbyt podobne do oryginałów, a więc wnosić mniej nowej różnorodności. Są to na razie wnioski jakościowe z kontaktówek, nie dowód wpływu na jakość klasyfikacji.

Kontaktówki: [IP-Adapter 0.3](data/pools/m3-ip-adapter-scale-0.3/contact-sheet.jpg), [0.5](data/pools/m3-ip-adapter-scale-0.5/contact-sheet.jpg), [0.7](data/pools/m3-ip-adapter-scale-0.7/contact-sheet.jpg), [1.0](data/pools/m3-ip-adapter-scale-1.0/contact-sheet.jpg); [img2img 0.3](data/pools/m3-img2img-strength-0.3/contact-sheet.jpg), [0.5](data/pools/m3-img2img-strength-0.5/contact-sheet.jpg), [0.7](data/pools/m3-img2img-strength-0.7/contact-sheet.jpg), [0.9](data/pools/m3-img2img-strength-0.9/contact-sheet.jpg).

### Walidacja klasyfikatora i wybór pul do testu

Po przeglądzie wizualnym przeprowadzono pięć sparowanych przebiegów walidacyjnych. Wszystkie 15 zdjęć źródłowych pozostawało w zbiorze treningowym w każdym podziale. Poniższe wartości są średnimi ± odchylenie standardowe między seedami; nie są wynikami testu.

| Warunek | Recall Egyptian Mau | Macro-F1 |
|---|---:|---:|
| Baseline wyłącznie na danych rzeczywistych | 62.00% ± 9.08% | 84.83% ± 3.21% |
| `m2-guidance-2` | 81.00% ± 6.52% | 85.41% ± 2.29% |
| `m3-img2img-strength-0.3` | 68.00% ± 5.70% | 84.95% ± 2.97% |
| `m3-ip-adapter-scale-0.7` | 70.00% ± 7.07% | 85.24% ± 2.67% |

Do testu wybrano po jednej puli z każdego trybu:

- **img2img, strength 0.3** — najwyższy średni recall i macro-F1 spośród ustawień img2img; dodatkowo najlepsza ocena wizualna tego trybu (8/10).
- **IP-Adapter, scale 0.7** — najwyższy średni recall i macro-F1 spośród ustawień IP-Adapter. Wybór opiera się na metrykach walidacyjnych, mimo że ocena wizualna wyniosła 3/10, wobec 4/10 dla scale 0.3.

Wyniki walidacji `m2-guidance-2` przewyższyły wybrane pule Meeting 3 pod względem obu podanych metryk. Wyboru ustawień dokonano przed testem; wyniki testowe nie były używane do zmiany tej decyzji.

### Wyniki testowe

Test przeprowadzono dla obu wybranych pul, baseline'u oraz porównawczej puli `m2-guidance-2`. Tabela przedstawia średnią ± odchylenie standardowe z pięciu sparowanych seedów:

| Warunek | Recall Egyptian Mau | Macro-F1 |
|---|---:|---:|
| Baseline wyłącznie na danych rzeczywistych | 63.33% ± 10.80% | 84.00% ± 1.41% |
| `m2-guidance-2` | 84.67% ± 8.69% | 86.42% ± 1.27% |
| `m3-img2img-strength-0.3` | 71.33% ± 12.61% | 84.70% ± 1.81% |
| `m3-ip-adapter-scale-0.7` | 69.33% ± 10.11% | 84.26% ± 1.30% |

W porównaniu sparowanym z baseline'em `img2img strength 0.3` poprawił średni recall o 8.00 p.p. i macro-F1 o 0.70 p.p. Recall był wyższy w każdym z pięciu splitów, a macro-F1 poprawił się w czterech i nie zmienił w jednym. `IP-Adapter scale 0.7` poprawił średni recall o 6.00 p.p. i macro-F1 o 0.26 p.p.; recall był wyższy we wszystkich splitach, natomiast macro-F1 wzrósł w trzech i spadł w dwóch.

Najlepszy wynik uzyskała pula porównawcza `m2-guidance-2`: względem baseline'u poprawiła recall o 21.33 p.p. i macro-F1 o 2.42 p.p. Przewaga utrzymała się nad każdą z wybranych pul Meeting 3 we wszystkich pięciu seedach. Średnio różnica względem `img2img strength 0.3` wyniosła 13.33 p.p. recall i 1.72 p.p. macro-F1, a względem `IP-Adapter scale 0.7` — 15.33 p.p. recall i 2.16 p.p. macro-F1.

W tym eksperymencie obie wybrane metody Meeting 3 poprawiły średni recall względem baseline'u, ale poprawa macro-F1 była niewielka. Żadna nie dorównała tekstowej puli `m2-guidance-2`, która osiągnęła najlepsze wyniki w obu metrykach. Test potwierdza więc ograniczoną korzyść wybranych pul Meeting 3 względem danych wyłącznie rzeczywistych, lecz nie przewagę nad porównawczą metodą Meeting 2.

Wyniki są oparte na pięciu sparowanych podziałach; każdy test zawiera 30 zdjęć Egyptian Mau, a podziały mogą częściowo współdzielić obrazy. Odchylenie standardowe opisuje zmienność między seedami, nie jest przedziałem ufności. Nie wyciągamy wniosków o istotności statystycznej ani o gwarantowanej przewadze poza tym eksperymentem.

## Meeting 4 — obserwacje wizualne, walidacja i wybór pul

Na podstawie przeglądu kontaktówek tła generowane w trybie outpaint oceniono jako niedopasowane do wnętrza zdjęć źródłowych. W porównaniu dwóch pul inpaint tła z `m4-inpaint-multiple` wydają się na ogół lepiej dopasowane, a widocznych artefaktów jest nieznacznie mniej niż w `m4-inpaint-single`. Są to obserwacje jakościowe, nie wyniki ewaluacji klasyfikatora.

Walidację przeprowadzono na pięciu seedach, z budżetem 55 obrazów syntetycznych na warunek i 15 zdjęciami źródłowymi pozostawionymi w treningu. Wartości w tabeli to średnia ± odchylenie standardowe:

| Warunek | Mau recall | Macro-F1 |
|---|---:|---:|
| Baseline wyłącznie na danych rzeczywistych | 62.00% ± 9.08% | 84.83% ± 3.21% |
| `m2-guidance-2` | 81.00% ± 6.52% | 85.41% ± 2.29% |
| `m3-img2img-strength-0.3` | 68.00% ± 5.70% | 84.95% ± 2.97% |
| `m3-ip-adapter-scale-0.7` | 70.00% ± 7.07% | 85.24% ± 2.67% |
| `m4-inpaint-single` | 66.00% ± 11.94% | 84.80% ± 4.08% |
| `m4-inpaint-multiple` | 66.00% ± 13.87% | 84.91% ± 4.28% |
| `m4-outpaint-1.5` | 70.00% ± 6.12% | 85.48% ± 3.48% |
| `m4-outpaint-2.0` | 70.00% ± 7.07% | 85.61% ± 2.53% |

Do testu wybrano `m4-inpaint-multiple`: oba ustawienia inpaint uzyskały taki sam średni Mau recall, a multiple miało nieznacznie wyższy średni macro-F1; wybór wspiera też lepsza ocena wizualna. Różnice walidacyjne są małe względem zmienności między seedami.

Zgodnie z wymaganiem kursu do testu wybrano również najlepszą pulę outpaint według walidacji: `m4-outpaint-2.0`. Obie pule outpaint uzyskały 70.00% średniego Mau recall, a skala 2.0 miała nieznacznie wyższy macro-F1 niż 1.5. Ten wybór metryczny nie zmienia negatywnej obserwacji wizualnej: wygenerowane tła nadal oceniono jako niedopasowane do zdjęć źródłowych.

### Wyniki testu końcowego

Poniższe wyniki dotyczą testu końcowego na pięciu seedach, a nie metryk treningowych. Każdy podział zawierał 30 zdjęć Egyptian Mau w zbiorze testowym. Wartości dla Meeting 4 podsumowano na podstawie przekazanych wyników zaokrąglonych do trzech miejsc po przecinku.

| Warunek | Mau recall | Macro-F1 |
|---|---:|---:|
| Baseline wyłącznie na danych rzeczywistych | 63.33% ± 10.80% | 84.00% ± 1.41% |
| `m2-guidance-2` | 84.67% ± 8.69% | 86.42% ± 1.27% |
| `m3-img2img-strength-0.3` | 71.33% ± 12.61% | 84.70% ± 1.81% |
| `m3-ip-adapter-scale-0.7` | 69.33% ± 10.11% | 84.26% ± 1.30% |
| `m4-inpaint-multiple` | 66.67% ± 13.94% | 84.00% ± 1.59% |
| `m4-outpaint-2.0` | 65.33% ± 9.01% | 83.70% ± 1.33% |

Względem baseline'u `m4-inpaint-multiple` zwiększył średni Mau recall o 3.33 p.p., przy takim samym średnim macro-F1. Recall był wyższy w trzech seedach i równy w dwóch; macro-F1 poprawił się w jednym seedzie, był równy w dwóch i niższy w dwóch. `m4-outpaint-2.0` zwiększył średni recall o 2.00 p.p., ale obniżył macro-F1 o 0.30 p.p.; recall był wyższy w trzech seedach, równy w jednym i niższy w jednym.

Obie pule Meeting 4 uzyskały niższy średni recall i macro-F1 niż porównawcza pula `m2-guidance-2`. Wypadły też słabiej od obu wybranych pul Meeting 3 w średnim recall i macro-F1. Wyniki wskazują więc na niewielką korzyść inpaintingu względem baseline'u w recall, bez poprawy macro-F1; dla outpaintingu niewielki wzrost recall łączył się z niższym macro-F1. Test nie porównuje klasyfikacyjnie `m4-inpaint-multiple` z `m4-inpaint-single`, ponieważ do testu wybrano tylko pierwszą pulę.

W każdym seedzie do treningu trafiało 55 obrazów z wybranej puli. W przypadku `m4-inpaint-multiple` obrazy rozkładały się między trzy prompty (16–20 obrazów na prompt, zależnie od seedu); w przypadku `m4-outpaint-2.0` wszystkie 55 używały jednego promptu opisującego domowe otoczenie. Różnorodność promptów inpaint ogranicza zależność od jednego rodzaju tła, natomiast pojedynczy prompt outpaint stwarza większe ryzyko skrótu tła. Same zagregowane metryki testowe nie dowodzą jednak, że klasyfikator faktycznie korzystał z tła. Wyniki pochodzą z pięciu seedów i nie stanowią dowodu istotności statystycznej ani gwarancji przewagi poza tym eksperymentem.
