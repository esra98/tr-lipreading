# Türkçe Dudak Okuma: Deney Raporu ve Benchmark Karşılaştırması

*Kasım 2026. Bu rapor, TR-LRS v3 üzerinde eğitilen dudak okuma modelinin (vsr_ft30) sonuçlarını, modeli yeniden
eğitmeden Türkçe dil modelleriyle yapılan iyileştirmeyi, 38 açık Türkçe dil modelinin taramasını ve dudak okuma
literatüründeki benchmark sonuçlarını bir araya getirir.*

Tüm deneyler `exp/decoder_tr/results/experiments.jsonl` deney kaydında tutulur (salt ekleme; geçersiz kayıtlar
silinmez, `-invalid` olarak işaretlenir). Tablolardaki kimlikler (E01, F4, S:…) o kayıttaki kimliklerdir.

---

## İçindekiler

1. [Özet](#1-özet)
2. [Model, veri ve değerlendirme](#2-model-veri-ve-değerlendirme)
3. [Temel sonuç ve hata analizi](#3-temel-sonuç-ve-hata-analizi)
4. [Eğitimsiz iyileştirme: dil modeliyle N-best yeniden puanlama](#4-eğitimsiz-iyileştirme-dil-modeliyle-n-best-yeniden-puanlama)
5. [Türkçe dil modeli taraması (38 model)](#5-türkçe-dil-modeli-taraması-38-model)
6. [Literatür benchmarkları (WER / CER)](#6-literatür-benchmarkları-wer--cer)
7. [Sınırlamalar ve açık noktalar](#7-sınırlamalar-ve-açık-noktalar)
8. [Dosyalar ve tekrar üretim](#8-dosyalar-ve-tekrar-üretim)

---

## 1. Özet

| Sistem (test, 6.173 klip, 43.491 kelime) | WER % | CER % | Yazım-adil WER % | Göreli WER düşüşü | Ek süre / klip |
|---|---|---|---|---|---|
| Auto-AVSR, Türkçe ince ayar (vsr_ft30), beam 40 — resmi değerlendirme | **34.06** | **16.93** | 33.96 | — | (VSR: 1,64 s) |
| + ModernBERT-TR-1k ile 40-best yeniden puanlama (F1) | 28.73 | 14.88 | — | %15,7 | +152 ms |
| **+ ModernBERT-TR-1k + önceki klip bağlamı (F4, önerilen)** | **28.46** | **14.67** | **28.20** | **%16,5** | **+310 ms** |
| + serbest ağırlıklı yeniden sıralama, ModernBERT bağlamlı + Mursit (F6) | 28.38 | 14.66 | 28.08 | %16,7 | > +310 ms |
| 40-best listesinin tavanı (oracle) | 20.57 | 11.95 | — | %39,6 | — |

- Dudak okuma modeli **yeniden eğitilmedi**; yalnızca hazır Türkçe dil modelleri kullanıldı. Ağırlıklar
  doğrulama (val) kümesinde ayarlandı, test kümesine bir kez uygulandı.
- F4'ün iyileştirmesi istatistiksel olarak anlamlı: WER farkı −5,61 puan, eşleştirilmiş bootstrap %95 güven aralığı
  [−5,95, −5,30].
- Önerilen sistem ek olarak klip başına ~0,31 s harcar (VSR çözümlemesi 1,64 s → ~1,95 s, **+%19**).
- Kelime silmeleri artmadı (içerik kelimesi silme 3,85 → 3,84 / 100 kelime). Çıktı, kesme işaretli doğru Türkçe
  yazımla verilir (`TÜRKİYE YE` → `Türkiye'ye`).
- 38 açık ağırlıklı dil modeli (8–9B dahil) tarandı. Hiçbiri 149M parametreli ModernBERT-TR-1k'yı geçemedi.
  Maskeli (BERT tipi) modeller, boyutlarından bağımsız olarak ilk sıralarda.
- Literatürle konum (bkz. [§6](#6-literatür-benchmarkları-wer--cer)):
  - İngilizce LRS3'te Auto-AVSR 19,1 WER alıyor (3.448 saat, dil modeliyle). Başlangıç modelimiz dil modelsiz
    20,3 alıyor.
  - Açık sözlüklü Türkçe dudak okumada yayımlanmış tek WER MultiVSR'ınki: 100 saatle 53,5, dil modelsiz, farklı
    test kümesinde. Diğer Türkçe çalışmalar kapalı küme sınıflandırması.
  - Güçlü İngilizce sistemlerde dış dil modeli %2–8 göreli kazanç sağlıyor, Türkçe'de bizim kazancımız %16,5.
    Bu henüz kontrollü bir karşılaştırma değil.

---

## 2. Model, veri ve değerlendirme

### 2.1 Model

| | |
|---|---|
| Mimari | Auto-AVSR görsel konuşma tanıma modeli (Ma ve ark., ICASSP 2023): 3B evrişim + ResNet-18 ön uç + Conformer kodlayıcı + Transformer çözücü, CTC/dikkat hibrit eğitim; 241M parametre |
| Başlangıç ağırlıkları | `vsr_trlrs2lrs3vox2avsp_base.pth` (İngilizce; LRS2 + LRS3 + VoxCeleb2 + AVSpeech) |
| Türkçe ince ayar | 30 epoch, ısınma 2 epoch, öğrenme oranı yeni katmanlar 1e-3, önceden eğitilmiş katmanlar 2e-5 (ilk epoch dondurulmuş), kare bütçesi 1.800 / güncelleme |
| Sözlük | SentencePiece unigram, 1.000 birim |
| Nihai model | epoch 20–29 kontrol noktalarının ortalaması |
| Çözümleme | beam 40, CTC ağırlığı 0,1, uzunluk bonusu 0, harici dil modeli yok |

### 2.2 Veri: TR-LRS v3

| | Eğitim | Doğrulama | Test | Toplam |
|---|---|---|---|---|
| Klip | 208.811 | 10.993 | 6.173 | 225.977 |
| Saat | 207,8 | 10,5 | 6,4 | 224,6 |
| Oturum | 37 | 37 | 2 (görülmemiş) | 39 |

- Kaynak: TBMM TV yayınları (TBMM sitesinden ve YouTube yüklemelerinden indirilmiş 39 kayıt).
- Etiketler Whisper ile otomatik üretildi (kelime zaman damgalarıyla); test kümesi bir insan tarafından
  denetlenmedi.
- Test kümesi eğitimde hiç görülmemiş iki oturumdan oluşur (`2025-2026-birlesim-3`, `yt-NPJohShU_iw`).
- Eğitim metni: 1,41M kelime, 208.811 cümle, 105.994 farklı kelime biçimi.

### 2.3 Metrikler

- **WER / CER**: Auto-AVSR'nin kendi metrik kodu (`avsr/utils/metrics.py`); etiket biçiminde (büyük harf,
  noktalama yok, kesme işaretli ekler ayrı kelime: `TÜRKİYE YE`). CER boşluklar çıkarılarak hesaplanır.
- **Yazım-adil WER**: hem referans hem çıktı yazılı Türkçeye çevrilir (kesmeli ekler birleştirilir), kesme işaretleri
  yok sayılır. Böylece `GAZZE Lİ` ile `GAZZELİ` arasındaki fark hata sayılmaz.
- **Göreli düşüş** = (WER_önce − WER_sonra) / WER_önce.
- **Güven aralığı**: kliplere göre eşleştirilmiş bootstrap, WER farkının %95 aralığı (puan).
- **Hız**: boşta RTX 2060 (6 GB). VSR süresi = video dönüşümü + kodlayıcı + beam arama (yüz kırpma hariç),
  60 rastgele test klibinin medyanı.

---

## 3. Temel sonuç ve hata analizi

### 3.1 Temel sonuç (E00, E19)

| Ayar | WER % | CER % | Not |
|---|---|---|---|
| beam 40, CTC 0,1 (resmi) | 34.06 | 16.93 | 1,64 s / klip (medyan) |
| beam 10 | +0,12 puan (p = 0,055) | — | 0,79 s / klip |
| yalnız CTC | 54.52 | — | |
| N-best hattının 1-best'i (yeniden üretim) | 34.07 | 16.94 | 60 klipte resmi çıktıyla %100 aynı |

### 3.2 Hata türleri (E01, E05, E13)

**Hata sınıfları (test, 1-best):**

| Hata türü | Hataların payı | WER puanı |
|---|---|---|
| Başka kelime (görsel benzerlik / visem karışıklığı) | %52,0 | 17,71 |
| Aynı kök, farklı ek | %16,3 | 5,55 |
| Silme | %13,8 | 4,69 |
| Fonksiyon kelimesi | %10,3 | 3,52 |
| Ekleme | %6,8 | 2,32 |
| Sayı | %0,5 | — |
| Kelime bölme | %0,3 | — |

- Ek hataları çoğunlukla hal ekleri (-N, -I, -E/-DE, -NIN). Bu ekler dudakta görünmez.
- **Biçimbilimsel (lemma) sınıflama** (zeyrek, val 3000 klip, 100 referans kelime başına; E13):

  | | Aynı lemma, farklı çekim | Başka kelime | Fonksiyon kelimesi silme | İçerik kelimesi silme | Ekleme | Toplam |
  |---|---|---|---|---|---|---|
  | 1-best | 4,74 | 26,78 | 1,10 | 4,83 | 3,00 | 40,44 |
  | Dil modeliyle | 4,16 | 24,18 | 1,18 | 4,98 | 2,38 | 36,88 |
  | Tavan (oracle) | 2,94 | 20,67 | 0,88 | 3,71 | 1,58 | 29,77 |

  Hataların yalnızca ~%12'si aynı lemmanın yanlış çekimi. ~%66'sı başka kelimeye karışma. Dil modeli kazancının
  çoğu bağlama uygun kelime seçiminden geliyor; ek düzeltmesi daha küçük bir pay.
- **Eğitim sıklığı etkisi**: eğitimde hiç görülmeyen kelimelerde doğruluk %26, 1–4 kez %40, 5–49 kez %57,
  50–499 kez %72, 500+ kez %81.
- **Silmeler (E05)**: 2.038 silme (%77 içerik, %15 fonksiyon kelimesi, %8 sayı). Silmelerin %32'si klibin ilk
  kelimesi. Klipler ilk kelimenin sesinden yalnızca 0,04 s önce başlıyor, dudak ise sesten önce hareket ediyor.
  İlk kelime doğruluğu %65,6, cümle ortasında %70,0.
- Diğer: 32 "TEŞEKKÜR EDERİM" halüsinasyonu, döngüye giren 26 klip (258 hata), 1.660 sözlükte olmayan kelime.

### 3.3 Yazım düzeltici (E06)

`orthography.py`, Whisper'ın ham metninden öğrenilen kurallarla kesme işaretli ekleri birleştirir ve büyük/küçük
harfi geri yükler. Test referanslarında birleştirme kesinliği %97,6, duyarlılığı %98,1 (700 birleştirme).
Yazım-adil WER 33,96, etiket WER'i 34,06: yazım farkları yalnızca 0,1 puan. Kazanç, kullanıcının okuduğu
metnin doğru Türkçe olmasında.

---

## 4. Eğitimsiz iyileştirme: dil modeliyle N-best yeniden puanlama

### 4.1 Yöntem

1. VSR modeli her klip için beam 40 ile çözümlenir. 40 aday ve her birinin çözücü (dec) ile CTC puanı saklanır.
2. Her aday yazılı Türkçeye çevrilir (`orthography.py`) ve bir dil modeliyle puanlanır.
   - **Maskeli modeller** (BERT, ModernBERT, Mursit): sözde log-olabilirlik (PLL). Her token sırayla
     maskelenir; tüm maskeli kopyalar tek grupta (batch) hesaplanır.
   - **Önceki klip bağlamı**: bir önceki klibin kendi 1-best çıktısı (referans değil) başa eklenir; yalnızca
     mevcut klibin tokenları puanlanır.
3. Nihai puan: `(1 − c)·dec + c·ctc + Σ λᵢ·LMᵢ + β·kelime_sayısı`. c, β, λ ızgara aramasıyla val 3000 klipte
   ayarlanır. Geliştirme sırasında val iki yarıya bölündü (2 katlı çapraz doğrulama). Test bir kez, en sonda
   kullanıldı.

### 4.2 Tavan (oracle) analizi

Oracle, listedeki en az hatalı adaydır; yeniden puanlamanın ulaşabileceği en iyi sonuç.

| Liste | Küme | 1-best WER | Oracle WER | Oracle CER |
|---|---|---|---|---|
| beam 10 (~20 aday) | val 3000 (E09) | 40.44 | 29.77 | 17.45 |
| beam 10 + tek-kelime düzenlemeleri (~60 aday) | val 3000 (E14) | 40.44 | 27.78 | 16.92 |
| beam 40, 40 aday | val 3000 (E20) | 40.11 | 25.66 | 15.67 |
| beam 10 | test (E12) | 34.16 | 24.46 | 13.53 |
| **beam 40, 40 aday** | **test (F0)** | **34.07** | **20.57** | **11.95** |

Ek varyantı genişletmenin tavanı (E08, test): tüm "aynı kök–farklı ek" hataları doğru seçilseydi WER 28,93,
fonksiyon kelimesi silmeleri de düzeltilseydi 28,1 olurdu.

### 4.3 Geliştirme deneyleri (val 3000 klip, 2 katlı çapraz doğrulama)

| Kimlik | Liste | Dil modeli | WER (1-best → sonra) | Göreli düşüş | %95 GA (puan) |
|---|---|---|---|---|---|
| E11e | beam 10 | yok (yalnız dec/ctc/β ayarı) / iç dil modeli | 40.44 → 39.84 | %1,5 | [−0,92, −0,30] |
| E11d | beam 10 | Türkçe GPT-2-large, sağdan sola | 40.44 → 39.81 | %1,6 | [−1,02, −0,29] |
| E11c | beam 10 | Türkçe GPT-2-large (774M) | 40.44 → 38.73 | %4,2 | [−2,11, −1,31] |
| E11b | beam 10 | Mursit-Large (PLL) | 40.44 → 37.19 | %8,1 | [−3,71, −2,79] |
| E11a | beam 10 | ModernBERT-TR-1k (PLL) | 40.44 → 37.14 | %8,2 | [−3,75, −2,86] |
| E11f | beam 10 | ModernBERT + Mursit | 40.44 → 36.88 | %8,8 | [−4,01, −3,12] |
| E11g–i | beam 10 | + GPT-2 / sağdan sola / iç LM eklenmesi | 40.44 → 36.98 | %8,6 | ek kazanç yok |
| E15b | genişletilmiş liste | ModernBERT | 40.44 → 36.66 | %9,4 | [−4,21, −3,35] |
| E15d | genişletilmiş liste | ModernBERT + Mursit | 40.44 → 36.68 | %9,3 | [−4,21, −3,34] |
| E17b | genişletilmiş, serbest ağırlık | ModernBERT + Mursit | 40.44 → 36.50 | %9,7 | — |
| E18a | beam 10 | ModernBERT + önceki klibin *referansı* (üst sınır) | 40.44 → 36.55 | %9,6 | [−4,36, −3,43] |
| E21a | beam 40 | ModernBERT | 40.11 → 35.67 | %11,1 | [−4,93, −3,95] |
| E21d | beam 40 | BERTurk | 40.11 → 35.73 | %10,9 | [−4,90, −3,92] |
| E21c | beam 40 | Mursit-Large | 40.11 → 35.58 | %11,3 | [−5,00, −4,00] |
| **E21e** | **beam 40** | **ModernBERT + önceki klibin kendi 1-best'i** | **40.11 → 35.10** | **%12,5** | **[−5,51, −4,51]** |
| E21g | beam 40 | ModernBERT bağlamlı + Mursit | 40.11 → 35.07 | %12,6 | [−5,58, −4,54] |

Pilot (500 val klibi, aynı ağırlıklar; E16): beam 10 → %9,4, beam 40 → %11,8, ayna görüntü (flip) test-zamanı
çoğaltma → %7,5. Beam 40 listesi zaten resmi ayar olduğu için ek çözümleme maliyeti yok. Flip TTA yeniden
puanlamadan sonra katkı vermedi.

**Çıkarımlar**

- Maskeli modeller (PLL) soldan sağa modellerden açıkça iyi: %8 düşüşe karşı %4.
- İç dil modeli (VSR çözücüsü, videosuz) neredeyse hiç katkı vermiyor. Çözücü yalnızca 1,4M kelimelik meclis
  metni görmüş; harici dil modelinin gerekçesi bu.
- Geniş aday listesi (beam 40) en büyük ek kazancı veriyor. Tek-kelime genişletmesi küçük bir katkı sağlıyor ama
  içerik kelimesi silmelerini artırıyor (4,83 → 6,38 / 100 kelime); bu yüzden nihai sisteme alınmadı.
- Önceki klip bağlamı gerçekçi biçimde de (modelin kendi çıktısıyla) çalışıyor: %11,1 → %12,5.

### 4.4 Nihai test sonuçları (F0–F6)

Ağırlıklar val 3000 klipte ayarlandı, test 6.173 klipte bir kez değerlendirildi. Ayarlı ağırlıklar dil modelsiz
durumda: c = 0, β = −0,75 (test WER 33,87).

| Kimlik | Sistem | Ağırlıklar | Test WER | Test CER | Göreli WER düşüşü | %95 GA | TBMM / YouTube WER |
|---|---|---|---|---|---|---|---|
| F0 | 1-best (beam 40) | — | 34.07 | 16.94 | — | — | 33.51 / 34.66 |
| F3 | BERTurk PLL | c 0, β −0,25, λ 0,35 | 29.24 | 15.30 | %14,2 | [−5,17, −4,46] | 29.00 / 29.50 |
| F2 | Mursit-Large PLL | c 0, β 0, λ 0,25 | 28.84 | 14.94 | %15,3 | [−5,56, −4,89] | 28.59 / 29.11 |
| F1 | ModernBERT-TR-1k PLL | c 0,1, β 0, λ 0,3 | 28.73 | 14.88 | %15,7 | [−5,67, −5,02] | 28.31 / 29.18 |
| **F4** | **ModernBERT-TR-1k + önceki klip bağlamı** | **c 0,1, β 0, λ 0,3** | **28.46** | **14.67** | **%16,5** | **[−5,95, −5,30]** | **28.13 / 28.81** |
| F5 | F4 + Mursit (λ_Mursit = 0 seçildi → F4 ile aynı) | | 28.46 | 14.67 | %16,5 | | |
| F6 | serbest ağırlıklı yeniden sıralama: ModernBERT bağlamlı + Mursit | dec 1, ctc 0,15, λ 0,275 / 0,1, kelime −0,625 | 28.38 | 14.66 | %16,7 | [−6,02, −5,39] | 28.07 / 28.70 |
| | Oracle (40-best) | | 20.57 | 11.95 | %39,6 | | 20.59 / 20.55 |

- F4, 2.031 klipte sonucu iyileştirdi, 477 klipte kötüleştirdi.
- Val'de beklenen %12,5'lik düşüş testte %16,5 oldu. Test kümesinin 1-best WER'i (34,1) val'den (40,1)
  düşük; aynı mutlak düzeltme göreli olarak daha büyük görünüyor.

**Hata türlerine etkisi (test, 100 referans kelime başına; F4m, F6m)**

| | Aynı lemma, farklı çekim | Başka kelime | Fonksiyon kelimesi silme | İçerik kelimesi silme | Ekleme | WER | Yazım-adil WER |
|---|---|---|---|---|---|---|---|
| 1-best | 4,53 | 22,48 | 0,83 | 3,85 | 2,37 | 34,07 | 33,97 |
| **F4 (önerilen)** | **3,67** | **18,17** | **0,84** | **3,84** | **1,94** | **28,46** | **28,20** |
| F6 | 3,63 | 17,97 | 0,91 | 4,23 | 1,63 | 28,38 | 28,08 |

F6 daha düşük WER verse de içerik kelimesi silmelerini artırıyor (3,85 → 4,23). Kullanıcıya kelime eksik
gösterilmemesi kısıtı nedeniyle **F4 önerilen sistemdir**. F4'te silmeler değişmiyor; kazanç kelime seçimi
(−4,3 puan), ek seçimi (−0,9 puan) ve daha az eklemeden (−0,4 puan) geliyor.

### 4.5 Hız (boşta RTX 2060)

| Bileşen | Klip başına süre (medyan) |
|---|---|
| VSR çözümlemesi, beam 40 (E19) | 1,641 s |
| VSR çözümlemesi, beam 10 | 0,787 s |
| ModernBERT-TR-1k, 10 aday, bağlamsız | 36–37 ms |
| ModernBERT-TR-1k, 40 aday, bağlamsız (F1) | 151–155 ms (+%9) |
| ModernBERT-TR-1k, 10 aday, bağlamlı | 75–78 ms |
| **ModernBERT-TR-1k, 40 aday, bağlamlı (F4)** | **306–316 ms (+%19)** |

Bağlam, puanlanan dizinin uzunluğunu yaklaşık iki katına çıkardığı için süre de iki katına çıkıyor. 22 Kasım'daki
ilk ölçümler (40 aday: 372 ve 821 ms) birbiriyle tutarsızdı; GPU muhtemelen paylaşımlıydı. Bu tablo 23 Kasım'da
GPU'nun boş olduğu doğrulanarak üç kez tekrarlanan ölçümlerdir (L:modernbert-1k-idle-repeat).

---

## 5. Türkçe dil modeli taraması (38 model)

### 5.1 Yöntem

Her model, iyi/kötü cümle çiftlerinde iyi cümleye daha yüksek olasılık verip vermediğine göre ölçüldü
(log p(iyi) > log p(kötü) ise doğru).

| Çift kümesi | Çift | Nasıl üretildi |
|---|---|---|
| TurBLiMP (Başar ve ark., EMNLP 2025) | 3.200 | 16 dilbilgisi olgusu × 200 çift; tablo makro ortalamayı verir |
| VSR-ek | 1.118 | val referansı ↔ aynı cümle, modelin yaptığı aynı kök–yanlış ek hatasıyla |
| VSR-kelime | 5.095 | val referansı ↔ aynı cümle, modelin yaptığı başka-kelime hatasıyla |
| VSR-fonksiyon | 216 | val referansı ↔ modelin sildiği fonksiyon kelimesi eksik cümle |

- VSR çiftleri val kümesinin 1-best çıktısından üretildi; test verisi model seçiminde kullanılmadı.
- Puanlama türleri:
  - soldan sağa (causal) ve sağdan sola modeller için cümle log-olasılığı;
  - seq2seq (T5/BART) için çözücü olasılığı; kaynakta yalnızca bir maske tokenı (VBART'ta maske tokenı sözlük
    dışında olduğu için yalnızca bitiş tokenı) var;
  - maskeli modeller için PLL (`mlm`; `mlmw` = kelime bazlı soldan sağa maskeleme).
- 6 GB GPU'ya sığmayan modeller 4-bit (nf4) yüklendi. 8–9B modellerde bazı katmanlar ve çıkış katmanı CPU'da fp32
  çalıştırıldı (CPU taşırma).
- Doğruluk kontrolleri:
  - CPU taşırma, aynı modelin tamamen GPU'daki hâliyle aynı sonucu verdi (çift uyumu %99,6–100; C:offload-check).
  - 4-bit sıkıştırmanın etkisi ihmal edilebilir: Kumru-2B'de VSR-ek doğruluğu 75,8 (fp16) ve 76,0 (4-bit).

### 5.2 Sonuçlar

Sıralama, WER kazancını en iyi öngören VSR-ek ve VSR-kelime sütunlarına göre. Parametre sayısı nominaldir.

| # | Model | Tür / mimari | Parametre | Köken ve Türkçe veri | TurBLiMP | VSR-ek | VSR-kelime | VSR-fonksiyon |
|---|---|---|---|---|---|---|---|---|
| 1 | newmindai/Mursit-Large | maskeli kodlayıcı (PLL) | 403M | sıfırdan, 113B token | 93.9 | **79.4** | **90.1** | 58.3 |
| 2 | boun-tabilab/TabiBERT | maskeli kodlayıcı | 150M | sıfırdan, 1T token | 93.2 | 78.6 | 88.7 | 53.2 |
| 3 | **ytu-ce-cosmos/modernbert-tr-base-1k** | **ModernBERT (maskeli)** | **149M** | **sıfırdan, 144B token** | **94.6** | **78.3** | **89.9** | **56.0** |
| 4 | dbmdz/bert-base-turkish-cased (BERTurk) | BERT-base | 111M | 35 GB metin | 93.3 | 77.7 | 89.6 | 53.2 |
| 5 | ytu-ce-cosmos/turkish-large-bert-cased | BERT-large | 338M | sıfırdan | 93.7 | 77.3 | 89.3 | 54.2 |
| 6 | ytu-ce-cosmos/modernbert-tr-base | ModernBERT | 149M | sıfırdan | 93.5 | 76.4 | 88.6 | 53.7 |
| 7 | newmindai/Mecellem-Qwen3-4B-TR (4-bit) | soldan sağa | 4,4B | Qwen3-4B + ~96B genel + 13B hukuk Türkçesi | **95.8** | 76.0 | 86.8 | 37.5 |
| 8 | vngrs/Kumru-2B-Base | soldan sağa (Mistral mimarisi) | 2,4B | sıfırdan, 300B token, 50k Türkçe BPE | 93.9 | 75.8 | 88.3 | 38.9 |
| 9 | boun-tabi-LMG/TURNA | seq2seq (UL2/T5) | 1,1B | sıfırdan, 42,7B token | 91.5 | 75.7 | 84.4 | 36.1 |
| 10 | ytu-ce-cosmos/Turkish-Gemma-9b-v0.1 (4-bit, CPU taşırma) | soldan sağa | 9,2B | Gemma-2-9B + Türkçe CPT + SFT + DPO | 93.8 | 75.7 | 84.3 | 42.1 |
| 11 | jhu-clsp/mmBERT-base | çok dilli maskeli | 308M | çok dilli | 88.0 | 74.7 | 80.2 | 53.2 |
| 12 | emrecanacikgoz/hamza-xl | soldan sağa (GPT-2) | 1,3B | sıfırdan | 95.4 | 74.5 | 87.9 | 38.4 |
| 13 | utter-project/EuroLLM1.5-9B-Base (4-bit, CPU taşırma) | soldan sağa | 9,2B | 35 dil | 92.5 | 73.0 | 83.7 | 33.8 |
| 14 | google/gemma-4-E2B (4-bit) | soldan sağa, çok kipli | 2,3B efektif | 140+ dil | 91.6 | 72.8 | 82.3 | 37.0 |
| 15 | newmindai/Mecellem-Qwen3-1.7B-TR | soldan sağa | 2,0B | Qwen3-1.7B + Türkçe CPT | 94.5 | 72.5 | 85.4 | 35.2 |
| 16 | ytu-ce-cosmos/turkish-gpt2-large | soldan sağa (GPT-2) | 774M | sıfırdan, CulturaX | 88.3 | 71.4 | 79.8 | 36.6 |
| 17 | ytu-ce-cosmos/Turkish-Gemma-4b-T1-Scout (4-bit) | soldan sağa, ajan/akıl yürütme | 4,3B | Gemma-3-4B-it + SFT/GRPO | 90.3 | 71.3 | 79.8 | 37.0 |
| 18 | TURKCELL/Turkcell-LLM-7b-v1 (4-bit) | soldan sağa, talimat | 7,4B | Mistral-7B + Türkçe token, 5B token | 91.1 | 71.2 | 79.5 | 37.5 |
| 19 | KOCDIGITAL/Kocdigital-LLM-8b-v0.1 (4-bit, CPU taşırma) | soldan sağa, talimat (QLoRA) | 8,0B | Llama-3-8B | 90.0 | 70.8 | 79.0 | 33.8 |
| 20 | swiss-ai/Apertus-v1.1-4B (4-bit) | soldan sağa | 4B | 1.811 dil | 89.8 | 70.5 | 81.3 | 31.5 |
| 21 | ytu-ce-cosmos/Turkish-Llama-8b-v0.1 (4-bit, CPU taşırma) | soldan sağa, CPT | 8,0B | Llama-3-8B + 30 GB Türkçe | 93.0 | 69.9 | 79.1 | 32.4 |
| 22 | utter-project/EuroLLM-1.7B | soldan sağa | 1,7B | 35 dil | 88.7 | 69.6 | 80.5 | 34.7 |
| 23 | serda-dev/Jamba2-3B-Turkish (4-bit) | hibrit SSM–Transformer | 3,0B | Jamba2-3B + 1B token (%80 Türkçe) | 87.9 | 68.7 | 76.9 | 29.6 |
| 24 | ytu-ce-cosmos/turkish-gpt2-medium | soldan sağa (GPT-2) | 355M | sıfırdan | 86.6 | 68.6 | 74.8 | 37.0 |
| 25 | Trendyol/Trendyol-LLM-8B-T1 (4-bit, CPU taşırma) | soldan sağa, akıl yürütme/sohbet | 8,2B | Qwen3-8B + Türkçe | 89.4 | 67.6 | 77.3 | 35.6 |
| 26 | Qwen/Qwen3.5-4B-Base (4-bit) | soldan sağa, hibrit | 4B | 201 dil | 82.7 | 67.4 | 72.7 | 28.7 |
| 27 | Qwen/Qwen3-4B-Base (4-bit) | soldan sağa | 4B | 119 dil | 85.0 | 66.1 | 76.1 | 31.5 |
| 28 | Qwen/Qwen3-1.7B-Base | soldan sağa | 1,7B | 119 dil | 84.4 | 65.7 | 74.4 | 28.2 |
| 29 | Qwen/Qwen3.5-2B-Base | soldan sağa, hibrit | 2B | 201 dil | 85.6 | 65.1 | 74.0 | 37.0 |
| 30 | bedop/LFM3-1.7B-Turkish | soldan sağa (sohbet modelinden LoRA) | 1,7B | az | 75.2 | 62.6 | 66.4 | 23.6 |
| 31 | Qwen/Qwen3-0.6B-Base | soldan sağa | 0,6B | 119 dil | 75.2 | 62.5 | 67.3 | 22.2 |
| 32 | ytu-ce-cosmos/previous-token-prediction-turkish-gpt2-large | sağdan sola (GPT-2) | 774M | sıfırdan | 69.9 | 58.5 | 61.9 | 19.4 |
| 33 | Qwen/Qwen3-8B-Base (4-bit, CPU taşırma) | soldan sağa | 8,2B | 119 dil | 70.3 | 57.1 | 61.2 | 17.6 |
| 34 | İç dil modeli (VSR çözücüsü, videosuz) | Transformer çözücü | 58M | 1,4M kelime meclis metni | 65.0 | 55.2 | 61.8 | 14.8 |
| 35 | ytu-ce-cosmos/turkish-gpt2 | soldan sağa (GPT-2) | 124M | sıfırdan | 62.8 | 50.8 | 57.3 | 26.9 |
| 36 | vngrs/VBART-Small-Base | seq2seq (mBART) | küçük | sıfırdan | 66.6 | 49.9 | 54.7 | 6.0 |
| 37 | vngrs/VBART-XLarge-Base | seq2seq (mBART) | 740M | sıfırdan | 57.4 | 46.9 | 49.2 | 10.6 |
| 38 | vngrs/VBART-Large-Base | seq2seq (mBART) | 387M | sıfırdan | 57.3 | 41.9 | 45.5 | 11.1 |

Kelime bazlı PLL (`mlmw`) varyantları: ModernBERT-TR-1k 95,1 / 78,4 / 88,2 / 59,7; Mursit-Large 94,4 / 78,6 /
89,0 / 64,8; BERTurk 94,4 / 77,6 / 87,2 / 56,0 (TurBLiMP / ek / kelime / fonksiyon). Fonksiyon kelimesinde daha iyi
ama ~3,5 kat yavaş; ek ve kelimede kazanç yok. Kumru-2B 4-bit: 94,1 / 76,0 / 88,1 / 37,5.

Tarama sırasında ayrıca 10 aday puanlama süresi ölçüldü. GPU başka işlerle paylaşımlı olduğu için bu süreler
yalnızca kabaca yorumlanmalı. CPU taşırmalı 8–9B modeller 10 aday için 1,2–4,1 s harcadı; hız bütçesinin çok
dışında.

### 5.3 Tarama ile WER kazancı arasındaki ilişki

| Dil modeli | VSR-kelime % | Val WER göreli düşüş (beam 10, E11) |
|---|---|---|
| Mursit-Large | 90,1 | %8,05 |
| ModernBERT-TR-1k | 89,9 | %8,16 |
| Türkçe GPT-2-large | 79,8 | %4,24 |
| Sağdan sola GPT-2-large | 61,9 | %1,57 |
| İç dil modeli | 61,8 | %1,50 |

VSR'den türetilmiş çiftler WER kazancını sıralı biçimde öngörüyor. TurBLiMP ise doygun (modellerin çoğu %88–96)
ve ayırt edici değil. Örneğin TurBLiMP birincisi Mecellem-4B (95,8), VSR-kelimede 7. sırada.

### 5.4 Bulgular

1. **Maskeli modeller ilk 6 sırada, boyuttan bağımsız.** Cümlenin iki yanını gördükleri için yanlış ek ve yanlış
   kelimeyi daha iyi yakalıyorlar.
2. **Boyut kazandırmıyor.** En iyi 8–9B model (Turkish-Gemma-9b) VSR-kelimede 84,3 alıyor. 2,4B Kumru 88,3,
   149M ModernBERT 89,9.
3. **Türkçe veri, tokenizer'dan ve boyuttan önemli.**
   - Qwen3-4B 76,1 → Mecellem-4B (Türkçe CPT) 86,8.
   - Qwen3-8B 61,2 → Trendyol-8B (Türkçe eğitim) 77,3.
   - Türkçe tokenizer'lar kelime başına 1,24–1,34 token kullanıyor, çok dilliler 1,9–2,4.
4. **Talimat/sohbet/akıl yürütme ayarı puanlamayı bozuyor.** Turkish-Gemma-4b-T1-Scout, Trendyol-T1, Kocdigital,
   Turkcell ve LFM3 kendi boylarındaki temel modellerin gerisinde.
5. **Soldan sağa modellerin hepsi fonksiyon kelimesi çiftlerinde şansın altında (%18–42).** Sebep uzunluk
   yanlılığı: kelime eksik, kısa cümleye daha yüksek olasılık veriyorlar. Maskeli modeller %53–65.
6. **Hibrit mimariler (Jamba2, Qwen3.5) ek kazanç sağlamıyor.**
7. **VBART koşulsuz puanlamada kullanılamaz.** Model anlamlı bir kaynak metin bekliyor; boş kaynakla puanları
   şansın altında. TURNA (UL2, maske tokenıyla) ise iyi çalışıyor (VSR-kelime 84,4).
8. **İç dil modeli şansa yakın (55–62).** Harici dil modeli ihtiyacının doğrudan kanıtı.
9. **Qwen3-8B-Base'in düşük skoru gerçek, ölçüm hatası değil** (C:qwen3-8b-check):
   - fp16 ve fp32 hesaplama aynı sonucu verdi (%59,8 / %60,9, çift uyumu %97,9).
   - 4-bit ve sıkıştırılmamış bf16 aynı tabloyu verdi. Token başına Türkçe kayıp 4,5 / 4,9; Qwen3-4B'de 2,4.
   - Dosya özetleri ve sürüm Hugging Face ile aynı.
10. **Mecellem modellerinin ilk ölçümü geçersiz sayıldı** (`-invalid`). Yayınlanan ağırlıklarda çıkış katmanı
    sıfırdı; giriş gömmeleriyle bağlanarak yeniden ölçüldü.

**Sonuç:** Hız/kalite dengesinde en iyi seçenek ModernBERT-TR-1k (149M, 40 aday için 152 ms). Mursit-Large
taramada biraz önde ama 2,7 kat büyük ve WER'de üstün değil (F2 28,84, F1 28,73).

---

## 6. Literatür benchmarkları (WER / CER)

Literatür taraması Kasım 2026'da yapıldı (arXiv, yayıncı sayfaları, GitHub README'leri). Satırlarda
**D** = sayı makalenin kendi tablosundan/metninden okundu, **İ** = ikincil kaynak (parantez içinde hangi kaynak
olduğu). Sayıların çoğu PDF'ten otomatik metin çıkarımıyla okundu; makaleye alıntılamadan önce tekrar kontrol
edilmeli.

**Okuma notları**

- **Saat sayımı makaleden makaleye değişiyor.** Kimi toplamlar LRW'yi (157 saat, kelime düzeyi) ve otomatik
  etiketli veriyi (VoxCeleb2, AVSpeech, YouTube) içeriyor. "Etiketli" saatlerin bir kısmı insan değil ASR
  etiketidir.
- **Dış dil modeli kullanımı farklı.** Auto-AVSR makalesindeki 19,1 WER dil modeli füzyonuyla; aynı ekibin GitHub
  modelleri dil modelsiz çözümlüyor. Bizim 34,06'lık temel sonucumuz da dil modelsiz.
- **Test kümeleri aynı değil.** Eski LRS3 test sürümü 1.452 cümle, güncel v0.4 1.321 cümle. mTEDx test
  kümeleri makaleye göre farklı süzülmüş.
- **CER İngilizce'de neredeyse hiç raporlanmıyor.** Çince/Japonca/Korece'de ise CER birimi karakter, hece, mora
  veya kana olabiliyor; diller arası doğrudan karşılaştırılamaz.
- **Diller arası WER karşılaştırması yanıltıcı olabilir.** Türkçe sondan eklemeli; kelimeler uzun ve tek ek
  hatası bütün kelimeyi yanlış sayar.

### 6.1 Bizim sonucumuz (referans satır)

| Model | Test | Türkçe etiketli saat | Ön eğitim | Etiket | Dış LM | WER % | CER % |
|---|---|---|---|---|---|---|---|
| vsr_ft30 (Auto-AVSR → Türkçe ince ayar) | TR-LRS v3 test (6,4 saat, 2 görülmemiş oturum) | 207,8 | İngilizce Auto-AVSR VSR, 3.291 saat | otomatik (Whisper) | yok | 34.06 | 16.93 |
| + ModernBERT-TR-1k yeniden puanlama + önceki klip bağlamı (F4) | aynı | 207,8 | aynı | aynı | maskeli LM, N-best | **28.46** | **14.67** |

### 6.2 İngilizce — LRS3 testi (cümle düzeyi, yalnız video)

| Model | Yıl, yayın | Etiketli saat | Etiketsiz ön eğitim (saat) | Dış LM | VSR WER % | ASR WER | AVSR WER | Kaynak | |
|---|---|---|---|---|---|---|---|---|---|
| LP Conformer (Chang ve ark.) | 2023, ICASSP 2024 | 100.000 (YouTube, otomatik) + LRS3 | — | yok | **12,8** | — | 0,9 | arxiv.org/abs/2302.10915 | D (başka kaynaklar 12,5) |
| SynthVSR Large | 2023, CVPR | 3.068 + 3.652 sentetik | — | var | 16,9 (LM'siz 18,2) | — | — | arxiv.org/abs/2303.17200 | D |
| ViT3D-CM (Serdyuk ve ark.) | 2022, Interspeech | 90.000 (YouTube) | — | yok | 17,0 (arXiv v1: 19,3) | 1,6 | 1,6 | arxiv.org/abs/2201.10439 | D |
| Teng ve ark. V-ASR / PV-ASR (fonem → NLLB) | 2025, ICASSP 2026 | 438 (Auto-AVSR'den başlatılmış) | — | NLLB-1.3B | 17,3 / 20,3 | — | — | arxiv.org/abs/2507.18863 | D |
| USR 2.0 Huge | 2026, ICLR | 656 | 2.649 | yok | 17,6 | 0,9 | 0,8 | arxiv.org/abs/2602.19316 | D |
| VALLR (Llama-3.2-3B) | 2025, ICCV | 30 (tutarsızlıklar var) | — | LLM | 18,7 | — | — | arxiv.org/abs/2503.21408 | D (dikkatle) |
| SynthVSR Base | 2023, CVPR | 3.068 + 3.652 sentetik | — | var | 18,7 (LM'siz 19,4) | — | — | arxiv.org/abs/2303.17200 | D |
| **Auto-AVSR (Ma ve ark.)** | **2023, ICASSP** | **3.448 (818 insan + 2.630 otomatik)** | — | **Transformer LM (yalnız VSR)** | **19,1** | **1,0** | **0,9** | arxiv.org/abs/2303.14307 | D |
| DLLM-VSR (USR 2.0 kodlayıcı + Dream-7B) | 2026, EMNLP | 433 | 3.305 | difüzyon LLM | 19,4 | — | — | arxiv.org/abs/2605.28456 | D |
| Auto-AVSR, 2.922 saat | 2023, ICASSP | 2.922 | — | var | 20,0 | 1,0 | — | 2303.14307 | D |
| BRAVEn Large + öz-eğitim | 2024, ICASSP | 30 / 433 | 3.052 / 2.649 | var | 20,0 / 20,1 (LM'siz 21,3 / 20,9) | 1,7 / 1,1 | — | arxiv.org/abs/2404.02098 | D |
| **auto_avsr GitHub `vsr_trlrs2lrs3vox2avsp_base` (bizim başlangıç modelimiz)** | **2023** | **3.291** | — | **yok** | **20,3** | — | — | github.com/mpc001/auto_avsr | İ (README) |
| USR Large | 2024, NeurIPS | 433 | 1.326 | var | 21,5 (LM'siz 22,3) | 1,2 | 1,1 | arxiv.org/abs/2411.02256 | D |
| USR 2.0 Large | 2026, ICLR | 433 | 1.326 | yok | 21,5 | 1,3 | 1,0 | 2602.19316 | D |
| SyncVSR Base | 2024, Interspeech | 1.992 (VoxCeleb2, otomatik) | — | var | 21,5 (LM'siz 23,4) | — | — | arxiv.org/abs/2406.12233 | D |
| Auto-AVSR, 2.396 saat | 2023, ICASSP | 2.396 | — | var | 21,9 | 1,1 | — | 2303.14307 | D |
| DLLM-VSR (AV-HuBERT kodlayıcı) | 2026, EMNLP | 433 | 1.759 | difüzyon LLM | 21,9 | — | — | 2605.28456 | D |
| Yuan ve ark. (Llama3-8B + video üst verisi) | 2025, ICCV | 433 | 1.759 | LLM | 22,03 (üst verisiz 24,92) | — | — | ICCV 2025 açık erişim | D |
| RAVEn Large + öz-eğitim | 2023, ICLR | 433 / 30 | 1.759 | var | 23,1 / 23,8 (LM'siz 24,4 / 24,8) | 1,4 / 1,9 | — | arxiv.org/abs/2212.06246 | D |
| Auto-AVSR, LRW+LRS3+VoxCeleb2 | 2023, ICASSP | 1.902 | — | var | 23,5 | 1,0 | 1,0 | 2303.14307 | D |
| USR 2.0 Large, 30 saat | 2026, ICLR | 30 | 1.326 | yok | 23,7 | 2,3 | 2,2 | 2602.19316 | D |
| Llama-AVSR (AV-HuBERT-L + Llama-3.1-8B) | 2024, ICASSP 2025 | 1.756 / 433 / 30 | AV-HuBERT-L | LLM | 24,0 / 25,3 / 28,4 | 0,79 | 0,77 | arxiv.org/abs/2409.12319 | D |
| Prajwal ve ark. (AV-HuBERT + Whisper çözücü) | 2024, Interspeech | 433 | 1.759 | yok | 24,3 | — | — | ISCA arşivi | D |
| auto_avsr GitHub `vsr_trlrs3vox2_base` | 2023 | 1.759 | — | yok | 24,6 | 1,0 | — | GitHub README | İ |
| Jain & Harte, VSP-LLM + Llama-2-13B | 2025, ICASSP 2026 | 657 | 1.759 | LLM | 24,7 | — | — | arxiv.org/abs/2509.14880 | D |
| VSP-LLM (Llama-2-7B) | 2024, EMNLP Findings | 433 / 30 | 1.759 | LLM | 25,4 / 29,8 | — | — | arxiv.org/abs/2402.15151 | D |
| Lip2Vec Large | 2023, ICCV | 433 | 1.759 | — | 26,0 | — | — | — | İ (USR) |
| VATLM Large + öz-eğitim | 2022, IEEE TMM | 433 / 30 | 1.759 + ses/metin | yok | 26,2 / 27,6 | — | 1,2 | arxiv.org/abs/2211.11275 | D |
| Auto-AVSR, 1.344 saat | 2023, ICASSP | 1.344 | — | var | 26,6 | 1,3 | — | 2303.14307 | D |
| AV-HuBERT Large + öz-eğitim | 2022, ICLR | 433 / 30 | 1.759 | yok | 26,9 / 28,6 | 1,3 | 1,4 | arxiv.org/abs/2201.02184 | D |
| USR Large, 30 saat | 2024, NeurIPS | 30 | 1.326 | yok | 26,9 | 2,4 | 2,4 | 2411.02256 | D |
| u-HuBERT | 2022, NeurIPS | 433 | 1.759 (+452 ses) | yok | 27,2 | 1,4 | 1,2 | arxiv.org/abs/2207.07036 | D |
| AV-data2vec Large | 2023, ASRU | 433 | 1.759 | yok | 28,5 | 1,3 | 1,3 | arxiv.org/abs/2302.06419 | D |
| AV-HuBERT Large (yayımlanan model; Jain & Harte ölçümü) | 2025 | 433 | 1.759 | yok | 28,7 (**CER 18,7**) | — | — | 2509.14880 | D |
| VSP-LLM (Jain & Harte yeniden eğitimi) | 2025 | 433 | 1.759 | LLM | 28,5 (**CER 19,4**) | — | — | 2509.14880 | D |
| VTP (tüm veri / açık veri) | 2022, CVPR | 2.676 / 698 | — | GPT-2 yeniden puanlama | 30,7 / 40,6 | — | — | arxiv.org/abs/2110.07603 | D |
| Ma ve ark. (Nature MI) | 2022, NMI | 1.459 | — | Transformer LM | 31,5 (10 koşu ort. 32,1) | 2,0 | — | arxiv.org/abs/2202.13084 | D |
| Auto-AVSR, LRW+LRS2+LRS3 (yalnız insan etiketi) | 2023, ICASSP | 818 | — | var | 33,0 | 1,5 | — | 2303.14307 | D |
| RNN-T (Makino ve ark.) | 2019, ASRU | 31.000 (YouTube) | — | yok | 33,6 | 4,8 | 4,5 | arxiv.org/abs/1911.04890 | D (eski test) |
| AV-HuBERT Base | 2022, ICLR | 433 | 1.759 | yok | 34,8 | 2,0 | — | 2201.02184 | D |
| auto_avsr GitHub `vsr_trlrs3_base` | 2023 | 438 | — | yok | 36,0 | 2,0 | — | GitHub README | İ |
| Auto-AVSR, yalnız LRS3 | 2023, ICASSP | 438 | — | var | 36,3 | — | — | 2303.14307 | D |
| Ma ve ark., yalnız LRS3 | 2022, NMI | 438 | — | var | 37,9 | 2,3 | — | 2202.13084 | D |
| Ma ve ark. 2021 (Conformer) | 2021, ICASSP | 595 / 438 | — | Transformer LM | 43,3 / 46,9 | 2,3 | 2,3 | arxiv.org/abs/2102.06657 | D |
| V2P (Shillingford ve ark.) | 2019, Interspeech | 3.886 (kapalı veri) | — | 5-gram | 55,1 | — | — | arxiv.org/abs/1807.05162 | D (eski test) |
| TM-seq2seq / TM-CTC (Afouras ve ark.) | 2018, TPAMI | belirtilmemiş | — | karakter LSTM LM | 58,9 / 66,3 | 8,3 / 8,9 | 7,2 / 7,5 | arxiv.org/abs/1809.02108 | D (eski test) |

### 6.3 İngilizce — LRS2 testi

| Model | Yıl, yayın | Etiketli saat | Etiketsiz (saat) | Dış LM | VSR WER % | ASR | AVSR | Kaynak | |
|---|---|---|---|---|---|---|---|---|---|
| USR 2.0 Huge | 2026, ICLR | 656 | 2.649 | yok | **12,6** | 1,3 | 1,3 | 2602.19316 | D |
| **Auto-AVSR** | **2023, ICASSP** | **3.448** | — | **var** | **14,6** | **1,5** | **1,5** | 2303.14307 | D |
| USR Large | 2024, NeurIPS | 223 | 1.759 | var | 15,4 (LM'siz 16,0) | 1,9 | 1,9 | 2411.02256 | D |
| Teng ve ark. PV-ASR / V-ASR | 2025, ICASSP 2026 | 223 (Auto-AVSR'den başlatılmış) | — | NLLB | 16,0 / 17,1 | — | — | 2507.18863 | D |
| SyncVSR | 2024, Interspeech | 1.992 | — | var | 16,5 (LM'siz 18,5) | — | — | 2406.12233 | D |
| DLLM-VSR | 2026, EMNLP | 223 | 3.305 | difüzyon LLM | 16,8 | — | — | 2605.28456 | D |
| RAVEn Large + öz-eğitim | 2023, ICLR | 223 | 1.759 | var | 17,9 (LM'siz 19,3) | 2,3 | — | 2212.06246 | D |
| VALLR | 2025, ICCV | 28 | — | LLM | 20,8 | — | — | 2503.21408 | D |
| VTP (tüm veri / açık veri) | 2022, CVPR | 2.676 / 698 | — | GPT-2 | 22,6 / 28,9 | — | — | 2110.07603 | D |
| Jain & Harte VSP-LLM-13B | 2025, ICASSP 2026 | 657 | 1.759 | LLM | 23,1 | — | — | 2509.14880 | D |
| VATLM Large | 2022, IEEE TMM | LRS2 | 1.759 + ek | yok | 24,3 | — | 2,3 | 2211.11275 | D |
| Ma ve ark. (NMI) | 2022, NMI | 1.459 / 818 / 380 / 223 | — | var | 25,5 / 27,3 / 28,7 / 32,9 | 3,7–4,0 | — | 2202.13084 | D |
| Omni-AVSR-T (LLaMA-3.2-1B) | 2025, ICASSP 2026 | LRS2 | AV-HuBERT-L | LLM | 26,8 | 2,7 | 2,6 | arxiv.org/abs/2511.07253 | D |
| Auto-AVSR, 818 saat | 2023, ICASSP | 818 | — | var | 27,9 | 2,6 | — | 2303.14307 | D |
| Ma ve ark. 2021 | 2021, ICASSP | 381 / 224 | — | var | 37,9 / 39,1 | 3,9 / 4,3 | 3,7 / 4,2 | 2102.06657 | D |
| LiRA | 2021, Interspeech | 223 | 433 | var | 38,8 | — | — | — | İ (RAVEn, USR) |
| Pan ve ark. (wav2vec2 + MoCo) | 2022, ACL | 224 | 60.000 ses | yok | 43,2 | 2,7 | 2,6 | arxiv.org/abs/2203.07996 | D |
| TM-seq2seq / TM-CTC | 2018, TPAMI | belirtilmemiş | — | var | 48,3 / 54,7 | 9,7 / 10,1 | 8,5 / 8,2 | 1809.02108 | D |

### 6.4 Dış dil modelinin etkisi: İngilizce ile Türkçe

İngilizce makalelerde aynı modelin dil modelli ve dil modelsiz sonuçları:

| Çalışma | Test | LM'siz WER | LM'li WER | Göreli düşüş | LM kullanımı |
|---|---|---|---|---|---|
| Afouras ve ark. TM-seq2seq | LRS3 (eski) / LRS2 | 59,9 / 49,8 | 58,9 / 48,3 | %1,7 / %3,0 | karakter LSTM, sığ füzyon |
| Afouras ve ark. TM-CTC (zayıf, yalnız CTC) | LRS3 (eski) / LRS2 | 74,7 / 65,0 | 66,3 / 54,7 | %11,2 / %15,8 | aynı |
| VTP | LRS2 | 30,9 | 29,8 | %3,6 | GPT-2 beam yeniden puanlama |
| Ma ve ark. 2022 (NMI) Tablo S9, "iyileştirilmiş LM" (LM değişimi, LM'siz değil) | LRS3 / LRS2 | 40,6 / 35,9 | 39,1 / 35,0 | %3,7 / %2,5 | 16,2M kelimelik → 166M karakterlik Transformer LM |
| SynthVSR (30 saat / 438 saat / Base / Large) | LRS3 | 44,7 / 28,4 / 19,4 / 18,2 | 43,3 / 27,9 / 18,7 / 16,9 | %3,1 / %1,8 / %3,6 / %7,1 | Transformer LM |
| RAVEn (30 saat / 433 saat) | LRS3 | 24,8 / 24,4 | 23,8 / 23,1 | %4,0 / %5,3 | Transformer LM |
| RAVEn | LRS2 | 19,3 | 17,9 | %7,3 | aynı |
| BRAVEn (30 saat / 433 saat) | LRS3 | 21,3 / 20,9 | 20,0 / 20,1 | %6,1 / %3,8 | aynı |
| USR | LRS3 / LRS2 | 22,3 / 16,0 | 21,5 / 15,4 | %3,6 / %3,8 | sığ füzyon |
| SyncVSR (3 ayar) | LRS3 | 33,3 / 30,4 / 23,4 | 31,2 / 28,1 / 21,5 | %6,3 / %7,6 / %8,1 | belirtilmemiş |
| SyncVSR (3 ayar) | LRS2 | 30,7 / 22,0 / 18,5 | 28,9 / 20,0 / 16,5 | %5,9 / %9,1 / %10,8 | aynı |
| **Bizim (Türkçe, val 3000 klip)** | TR-LRS v3 val | 40,11 | 35,10 | **%12,5** | maskeli LM, 40-best yeniden puanlama |
| **Bizim (Türkçe, test)** | TR-LRS v3 test | 34,07 | 28,46 | **%16,5** | aynı |

- Güçlü İngilizce sistemlerde dış dil modeli tipik olarak **%2–8** göreli düşüş sağlıyor (SyncVSR LRS2'de %11'e
  kadar). Büyük kazanç yalnızca zayıf, CTC tabanlı modellerde görülüyor (%11–16).
- Türkçe'de, güçlü bir dikkat tabanlı modelin üstüne eğitimsiz yeniden puanlama **%16,5** düşüş veriyor. Bu,
  "sondan eklemeli ve dilbilgisine duyarlı Türkçe dil modelinden daha çok yararlanır" savını destekliyor.
- **Ancak kontrollü bir karşılaştırma değil.**
  - İngilizce sonuçlar beam içinde sığ füzyon kullanıyor; bizimki N-best yeniden puanlama.
  - İngilizce modeller 10–15 kat daha fazla veri görmüş; çözücüleri de çok daha fazla metin görmüş.
  - Bizim çözücümüz yalnızca 1,4M kelimelik meclis metni gördü.
  - Kontrollü karşılaştırma için aynı yeniden puanlamanın İngilizce Auto-AVSR modeline LRS3 testinde uygulanması
    planlandı ([§7](#7-sınırlamalar-ve-açık-noktalar)).
- Auto-AVSR makalesinde dil modelli / dil modelsiz tablosu yok. Makale dil modelini yalnız VSR'de kullanıyor
  (ASR/AVSR'de "ek iyileşme görülmediği için" kullanmıyor). GitHub modelleri (dil modelsiz) 36,0 / 24,6 / 20,3,
  makale (dil modelli) 36,3 / 23,5 / 19,1 veriyor. Saatler ve ayarlar farklı olduğu için bu bir ablasyon değil.

### 6.5 Diğer diller — cümle düzeyi, yalnız video

Saat = o dildeki etiketli saat; köşeli parantez = toplam / ön eğitim saati. "Otomatik" = ASR (Whisper vb.) etiketi.

**İspanyolca**

| Model | Yıl, yayın | Test | Saat (es) [toplam] | Etiket | WER % | CER % | Kaynak | |
|---|---|---|---|---|---|---|---|---|
| MultiVSR ortak model (Prajwal, Hegde, Zisserman) | 2025, ICASSP | MultiVSR-es | 963,8 [11.537, 10 dil] | otomatik | 37,04 | — | robots.ox.ac.uk/~vgg/publications/2025/Prajwal25 | D |
| ViSpeR temel model | 2024, arXiv | ViSpeR-es | 794 | otomatik | 39,4 | — | arxiv.org/abs/2406.00038 | D |
| MultiVSR ortak model | 2025, ICASSP | mTEDx-es | [11.537] | insan + otomatik | 42,25 | — | Prajwal 2025 | D |
| Kim ve ark. (ayrık görsel birimler, tek çok dilli model) | 2024, ACM MM | mTEDx-es | 384 [5.512] | insan + otomatik | 42,7 | — | arxiv.org/abs/2401.09802 | D |
| Tapu ve ark. VtoT (LLaMA 3.2B + QLoRA) | 2026, RomJIST | mTEDx-es | belirtilmemiş | insan | 44,18 | 22,48 | romjist.ro paper821 | D |
| Yeo ve ark. (Whisper etiketleri) | 2024, ICASSP | mTEDx-es | 384 (72 insan + 312 otomatik) [İngilizce 3.448 saatten başlatılmış] | insan + otomatik | 45,71 | 25,90 (İ: Tapu) | arxiv.org/abs/2309.08535 | D |
| Ma ve ark. | 2022, NMI | mTEDx-es | 87,1 [1.546] | insan | 56,3 | — | arxiv.org/abs/2202.13084 | D |
| Kim ve ark. (LMDecoder), Auto-AVSR başlangıçlı | 2023, ICCV | mTEDx-es | 74 + 992 ses-metin | insan | 56,96 | 32,28 (İ: Tapu) | arxiv.org/abs/2308.09311 | D |
| Zinonos ve ark. | 2023, ICASSP | mTEDx-es | 62 [1.333] | insan | — | 32,8 | arxiv.org/abs/2303.09455 | D |
| Ma ve ark. | 2022, NMI | CMU-MOSEAS-es | 87,1 [1.546] | insan | 43,9 | — | 2202.13084 | D |
| Gimeno-Gómez & Martínez-Hinarejos (konuşmacıya bağımlı, okuma) | 2025, LRE | VLRF | ~1 [>1.500 İngilizce] | insan | 24,8 | — | arxiv.org/abs/2502.00464 | D |
| Aynı yazarlar, TS-SAT (konuşmacı uyarlamalı) | 2022, IberSPEECH | LIP-RTVE (konuşmacıya bağımlı) | ~9 | insan | 24,9 | — | arxiv.org/abs/2311.12480 | D |
| Aynı yazarlar | 2025, LRE | LIP-RTVE (konuşmacıdan bağımsız) | ~9 | insan | 59,5 | — | 2502.00464 | D |

**Fransızca**

| Model | Yıl, yayın | Test | Saat (fr) [toplam] | Etiket | WER % | CER % | Kaynak | |
|---|---|---|---|---|---|---|---|---|
| ViSpeR temel model | 2024, arXiv | ViSpeR-fr | 872 | otomatik | 29,8 | — | 2406.00038 | D |
| MultiVSR ortak model | 2025, ICASSP | MultiVSR-fr | 510,2 [11.537] | otomatik | 34,63 | — | Prajwal 2025 | D |
| MultiVSR ortak model | 2025, ICASSP | mTEDx-fr | [11.537] | insan + otomatik | 52,39 | — | Prajwal 2025 | D |
| Tapu ve ark. VtoT | 2026, RomJIST | mTEDx-fr | — | insan | 54,47 | 35,45 | paper821 | D |
| Kim ve ark. (ayrık birimler) | 2024, ACM MM | mTEDx-fr | 331 | insan + otomatik | 55,2 | — | 2401.09802 | D |
| Yeo ve ark. | 2024, ICASSP | mTEDx-fr | 331 (85 insan + 246 otomatik) | insan + otomatik | 58,30 | 37,85 (İ) | 2309.08535 | D |
| Kim ve ark. (LMDecoder) | 2023, ICCV | mTEDx-fr | 86 + 1.163 ses-metin | insan | 64,92 | 42,69 (İ) | 2308.09311 | D |
| Ma ve ark. | 2022, NMI | mTEDx-fr / CMU-MOSEAS-fr | ~100 [1.559] | insan | 66,2 / 58,3 | — | 2202.13084 | D |
| Zinonos ve ark. | 2023, ICASSP | mTEDx-fr | 72 [1.333] | insan | — | 43,3 | 2303.09455 | D |

**İtalyanca**

| Model | Yıl, yayın | Test | Saat (it) [toplam] | Etiket | WER % | CER % | Kaynak | |
|---|---|---|---|---|---|---|---|---|
| MultiVSR ortak model | 2025, ICASSP | MultiVSR-it | 294,4 [11.537] | otomatik | 38,66 | — | Prajwal 2025 | D |
| MultiVSR ortak model | 2025, ICASSP | mTEDx-it | [11.537] | insan + otomatik | 44,57 | — | Prajwal 2025 | D |
| Tapu ve ark. VtoT | 2026, RomJIST | mTEDx-it | — | insan | 48,85 | 27,67 | paper821 | D |
| Kim ve ark. (ayrık birimler) | 2024, ACM MM | mTEDx-it | 152 | insan + otomatik | 49,7 | — | 2401.09802 | D |
| Yeo ve ark. | 2024, ICASSP | mTEDx-it | 152 (46 insan + 106 otomatik) | insan + otomatik | 51,79 | 29,83 (İ) | 2309.08535 | D |
| Ma ve ark. | 2022, NMI | mTEDx-it | 45,8 [1.505] | insan | 57,4 | — | 2202.13084 | D |
| Kim ve ark. (LMDecoder) | 2023, ICCV | mTEDx-it | 47 + 294 ses-metin | insan | 59,74 | 33,30 (İ) | 2308.09311 | D |
| Zinonos ve ark. | 2023, ICASSP | mTEDx-it | 40 [1.333] | insan | — | 35,1 | 2303.09455 | D |

**Portekizce**

| Model | Yıl, yayın | Test | Saat (pt) [toplam] | Etiket | WER % | CER % | Kaynak | |
|---|---|---|---|---|---|---|---|---|
| MultiVSR ortak model | 2025, ICASSP | MultiVSR-pt | 1.500,4 [11.537] | otomatik | 33,76 | — | Prajwal 2025 | D |
| Tapu ve ark. VtoT | 2026, RomJIST | mTEDx-pt | — | insan | 45,23 | 26,21 | paper821 | D |
| MultiVSR ortak model | 2025, ICASSP | mTEDx-pt | [11.537] | insan + otomatik | 45,25 | — | Prajwal 2025 | D |
| Yeo ve ark. | 2024, ICASSP | mTEDx-pt | 420 (82 insan + 338 otomatik) | insan + otomatik | 47,89 | 29,74 (İ) | 2309.08535 | D |
| Kim ve ark. (ayrık birimler) | 2024, ACM MM | mTEDx-pt | 420 | insan + otomatik | 50,6 | — | 2401.09802 | D |
| Ma ve ark. | 2022, NMI | CMU-MOSEAS-pt / mTEDx-pt | 99,1 [1.558] | insan | 51,4 / 61,5 | — | 2202.13084 | D |
| Kim ve ark. (LMDecoder) | 2023, ICCV | mTEDx-pt | 93 + 254 ses-metin | insan | 58,57 | 37,68 (İ) | 2308.09311 | D |
| Zinonos ve ark. | 2023, ICASSP | mTEDx-pt | 73 [1.333] | insan | — | 38,7 | 2303.09455 | D |

**Çince (Mandarin) — CER**

| Model | Yıl, yayın | Test | Saat (zh) [toplam] | Etiket | CER % | Kaynak | |
|---|---|---|---|---|---|---|---|
| Ma modeli + Pinyin rehberli LLM düzeltmesi (VALLR-Pin, Qwen3-4B) | 2025, arXiv | CMLR | CMLR | veri kümesi | 7,89 | arxiv.org/abs/2512.20032 | D |
| Ma ve ark. | 2022, NMI | CMLR | 61 [1.520] | insan | 8,0 | 2202.13084 | D |
| Ma ve ark., yalnız CMLR | 2022, NMI | CMLR | 61 | insan | 9,1 | 2202.13084 | D |
| MixSpeech | 2023 | CMLR | 61 | veri kümesi | 11,1 | arxiv.org/abs/2303.05309 | D |
| AV-HuBERT (MixSpeech yeniden üretimi) | 2023 | CMLR | 61 | veri kümesi | 12,7 | 2303.05309 | D |
| Zinonos ve ark. | 2023, ICASSP | CMLR | 60,5 [1.333] | insan | 15,8 | 2303.09455 | D |
| LipSound2 + LM (video → ses → ASR) | 2022, IEEE TNNLS | CMLR | CMLR | veri kümesi | 22,93 | arxiv.org/abs/2112.04748 | D |
| LIBS / CSSMCM (CMLR makalesi) / LipNet / WAS | 2019–2020 | CMLR | CMLR | veri kümesi | 31,27 / 32,48 / 33,41 / 38,93 | arxiv.org/abs/1911.11502, 1908.04917 | D/İ |
| CNVSRC 2024, en iyi açık izlek takımı (T170) | 2024 | CNVSRC-Single Eval (tek konuşmacı) | serbest | yarı otomatik | 30,06 | arxiv.org/abs/2506.02010 | D |
| NPU-ASLP (8 sistem ROVER) | 2024, NCMMSC | CNVSRC-Single Eval | 308 + 94 | yarı otomatik | 30,47 | arxiv.org/abs/2408.02369 | D |
| Liu ve ark. (Qwen2.5-32B, bağlam duyarlı yinelemeli çözümleme) | 2025, arXiv | CNVSRC-Single test | 83 | yarı otomatik | 38,18 | arxiv.org/abs/2506.02012 | D |
| CNVSRC 2024 / 2023 temel modeller | 2024 / 2023 | CNVSRC-Single Eval | 308 + 94 | yarı otomatik | 39,66 / 48,60 | 2506.02010, 2406.10313 | D |
| NPU-ASLP (ROVER) | 2024, NCMMSC | CNVSRC-Multi Eval (43 konuşmacı) | 308 + 29 | yarı otomatik | 34,30 | 2408.02369 | D |
| CNVSRC 2025 resmi temel model | 2025 | CNVSRC-Multi Eval | CN-CVS 1–3 + CNVSRC | — | 31,55 | GitHub CNVSRC2025 | D |
| CNVSRC 2024 / 2023 temel modeller | 2024 / 2023 | CNVSRC-Multi Eval | 308 + 29 | yarı otomatik | 52,20 / 58,37 | 2506.02010, 2406.10313 | D |
| ViSpeR temel model | 2024, arXiv | ViSpeR-zh | 787 | otomatik | 51,3 | 2406.00038 | D |
| MultiVSR ortak model | 2025, ICASSP | MultiVSR-zh | 269,7 | otomatik | 55,54 (WER olarak raporlanmış) | Prajwal 2025 | D |

**Diğer diller**

| Dil | Model | Yıl, yayın | Test | Saat [toplam] | Etiket | WER % | CER % | Kaynak | |
|---|---|---|---|---|---|---|---|---|---|
| Rusça | MultiVSR ortak / tek dilli | 2025, ICASSP | MultiVSR-ru | 844,9 [11.537] | otomatik | 39,49 / 52,94 | — | Prajwal 2025 | D |
| Almanca | MultiVSR ortak / tek dilli | 2025, ICASSP | MultiVSR-de | 653,0 | otomatik | 40,35 / 57,18 | — | Prajwal 2025 | D |
| Lehçe | MultiVSR ortak | 2025, ICASSP | MultiVSR-pl | 219,1 | otomatik | 40,44 | — | Prajwal 2025 | D |
| Japonca | MultiVSR ortak | 2025, ICASSP | MultiVSR-ja | 423,1 | otomatik | 37,21 | — | Prajwal 2025 | D |
| Japonca | Kondo & Tamura (İngilizceden aktarım / sıfırdan) | 2024, SIGUL | ROHAN (tek konuşmacı, okuma) | 7,7 | insan | — | 19,7 / 27,7 (katakana) | aclanthology.org/2024.sigul-1.19 | D |
| Korece | OLKAVS yalnız-video temel modeli | 2023, arXiv | OLKAVS **doğrulama** | derlem 1.150 | insan | 47,89 | 26,64 | arxiv.org/abs/2301.06375 | D |
| Korece | Cho & Yoon, Transformer-CTC | 2024, J. KIMST | TV yayını, 2,3 saat | 35,2 [252,8] | ASR + elle | — | 37,27 (hece) | koreascience.kr | D |
| Korece | Park ve ark. (kişiselleştirilmiş, ön baskı) | 2026, arXiv | OLKAVS | — | insan | — | 9,95–12,19 | arxiv.org/abs/2609.28988 | yalnız özet |
| Vietnamca | ViCocktail AV-HuBERT (İngilizce ön eğitimli) | 2025, Interspeech | ViCocktail test (~2 saat) | 269 | eğitim otomatik, test elle | 41,34 | — | arxiv.org/abs/2506.04635 | D |
| Vietnamca | Nguyen Huu & Ho Sy, ResNet3D + Zipformer | 2025, Model. Simul. Eng. | kendi kümesi (tek konuşmacı) | 115 | — | 27,14 | 20,45 | doi.org/10.1155/mse/2087573 | yalnız özet |
| Arapça | ViSpeR temel model | 2024, arXiv | ViSpeR-ar | 1.200 | otomatik | 47,8 | — | 2406.00038 | D |
| Farsça | Arman-AV, AV-HuBERT | 2023, arXiv | Arman-AV | ~220 (derlem) | otomatik (ticari ASR) | 72,83 | 48,54 | arxiv.org/abs/2301.10180 | D |
| Rumence | Tapu ve ark. VtoT (RoVSR'de ince ayar / sıfır atış) | 2026, RomJIST | RoVSR test (elle düzeltilmiş) | ~165 (derlem) | otomatik (WhisperX) | 59,14 / 81,23 | 38,21 / 50,18 | paper821 | D |
| Felemenkçe, Katalanca | MultiVSR (ortak modelden ince ayar) | 2025, ICASSP | MultiVSR-nl / -ca | 110 / 104 | otomatik | yalnız grafik (25 saatte ≈60) | — | Prajwal 2025 | D (metin) |

- MuAViC'teki Arapça, Almanca, Yunanca ve Rusça için yayımlanmış yalnız-video WER bulunamadı. MuAViC,
  Zero-AVSR, mWhisper-Flamingo ve XLAVS-R bu dillerde yalnız ASR/AVSR raporluyor. XLAVS-R ekinde İngilizce dışı
  VSR için yalnızca "90–100 WER civarı" deniyor.
- Hintçe ve diğer Hint dilleri, Tayca, Endonezce, Çekçe, Yunanca, Urduca ve Bengalce için cümle düzeyinde VSR
  sonucu bulunamadı.

### 6.6 Kelime düzeyi (kapalı küme) veri kümeleri — sınıflandırma doğruluğu, WER değil

| Veri kümesi (dil) | Boyut | En iyi / önemli sonuç | Doğruluk % | Kaynak |
|---|---|---|---|---|
| LRW-1000 / CAS-VSR-W1k (Çince) | 1.000 sınıf, 718.018 örnek | InfoSyncNet (2025) / SwinLip (2025) / SyncVSR (2024) / ilk temel model (2019) | 60,7 / 59,41 / 58,2 / 38,19 | arxiv.org/abs/2508.02460, 2505.04394, 2406.12233, 1810.06990 |
| LRWR (Rusça) | 235 sınıf, 117.500 örnek | ALN (2021) | 61 | arxiv.org/abs/2109.06692 |
| RUSAVIC (Rusça) | 62 sürücü komutu | 3DResNet-18 + BiLSTM (2022, LREC) | 64,09 | aclanthology.org/2022.lrec-1.166 |
| LRW-AR (Arapça) | 100 kelime, 20.000 video | Daou ve ark. (2024/2025) | 85,85 | arxiv.org/abs/2402.11520 |
| LRW-Persian (Farsça) | 743 kelime, 414.308 klip | MS-TCN temel modeli (2025) | 41,09 | arxiv.org/abs/2510.22716 |
| PLRW (Farsça) | 500 kelime, 244.000 video | AV-HuBERT öznitelikleri (2022) | 24,79 | arxiv.org/abs/2304.04068 |
| GLips (Almanca) | 500 kelime, ~250.000 klip | aktarım çalışması (2022, LREC) | yalnız eğriler | arxiv.org/abs/2202.13403 |

(Türkçe kelime düzeyi çalışmalar aşağıda, [§6.7](#67-türkçe)'de.)

### 6.7 Türkçe

**Açık sözlüklü (cümle düzeyi) Türkçe dudak okuma için yayımlanmış tek WER sonucu MultiVSR'dir.** Diğer bütün
Türkçe çalışmalar 6–113 sınıflı kapalı küme sınıflandırmasıdır. Yayımlanmış bir Türkçe VSR CER'i ve dil modeliyle
yeniden puanlama yapan bir Türkçe dudak okuma çalışması bulunamadı.

**Açık sözlüklü sonuçlar**

| Çalışma | Veri | Türkçe eğitim | Etiket | Dış LM | WER % | CER % | Kaynak |
|---|---|---|---|---|---|---|---|
| **Bu çalışma (vsr_ft30)** | TR-LRS v3 test: 6.173 klip, 6,4 saat, meclis | 207,8 saat (+ İngilizce 3.291 saat başlangıç) | otomatik (Whisper) | yok / ModernBERT-TR yeniden puanlama | **34,06 / 28,46** | **16,93 / 14,67** | bu rapor |
| MultiVSR, ortak modelden Türkçe ince ayar (Prajwal, Hegde, Zisserman) | MultiVSR-tr test: 240 klip, 0,62 saat, YouTube, elle düzeltilmiş | 25 / 50 / 75 / 100 saat (+ 11.537 saat çok dilli ön eğitim) | otomatik (WhisperX large-v3) | yok | 62,9 / 59,7 / 57,3 / 53,5 | — | robots.ox.ac.uk/~vgg/publications/2025/Prajwal25 (Şekil 4 çubuk etiketleri; tablo yok) |
| MultiVSR, Türkçe sıfırdan eğitim | aynı | ~100 saat | otomatik | yok | 97–105 (Felemenkçe/Katalanca/Türkçe aralığı) | — | aynı |

**Türkçe veri kümeleri**

| Veri kümesi | Yazarlar, yıl, yayın | İçerik ve düzey | Boyut | Erişim | Kaynak |
|---|---|---|---|---|---|
| SUTAV | Topkaya & Erdoğan, 2012, LREC | isim, rakam, şehir adı dizileri, 100 fonetik zengin cümle | 302 konuşmacı (SD) + 141 (HD) | yazarlardan istekle | aclanthology.org/L12-1262 |
| Atila & Sabaz kelime / cümle kümesi | Atila & Sabaz, 2022, JESTECH 35:101206 | 111 kelime + 113 sabit cümle (her cümle bir sınıf) | toplam 67.080 video; cümle kümesi 24 konuşmacı, 27.120 video (İ) | GitHub furkansabaz/TurkishLipReading (Drive bağlantısı) | doi.org/10.1016/j.jestch.2022.101206 |
| Türetilmiş kelimeli cümleler (SDW) | Sabaz, Atila, Dörterler & Uçan, 2026, SIViP 20(4):237 | sondan eklemeli yapıyı sınamak için türetilmiş kelimeli cümleler | özette yok | — | doi.org/10.1007/s11760-026-05252-2 |
| Visual Lip Reading Dataset in Turkish | Berkol ve ark., 2023, *Data* 8(1):15 | 5 kelime + 5 iki kelimelik ifade, doğal ortam (YouTube) | 2.335 klip | CC BY 4.0, Mendeley | doi.org/10.3390/data8010015 |
| Türkçe sayılar / 71 kelime | Pourmousa & Özen, 2022 ve 2024 | 20 sayı; 71 kelime (sıfat/isim/fiil) | 70 video; 72 kişi | kapalı | doi.org/10.46238/jobda.1100903; IJ-AI 13(3) |
| Türkçe rakamlar | Erbey & Barışçı, 2025, Applied Sciences 15(2):563 | rakamlar | özette yok | bilinmiyor | doi.org/10.3390/app15020563 |
| Kinect renk adları | Yargıç & Doğan, 2013, INISTA | 15 renk adı | belirtilmemiş | kapalı | doi.org/10.1109/INISTA.2013.6577656 |
| Turkish News Lip-Reading Spotting Benchmark | GitHub HuseyinK0r0glu (makale yok) | haber spikerleri, kelime ve cümle klipleri, Whisper etiketi | 67.563 klip, 180 saat | yalnız üst veri | github.com/HuseyinK0r0glu/turkish-lipreading-dataset |
| MultiVSR Türkçe alt kümesi | Prajwal ve ark., 2025, ICASSP | açık sözlük, cümle | 104,27 saat eğitim + 0,62 saat test | HF sindhuhegde/multivsr (Türkçe kliplerin dahil olduğu doğrulanamadı) | yukarıda |
| MARC Türkçe alt kümesi (Zero-AVSR) | Yeo ve ark., 2025, ICCV | otomatik etiket, Latinize metin (ı, ş, ğ kayıp) | 50,6 saat | GitHub JeongHun0716/zero-avsr | ICCV 2025 ek Tablo 9; VSR sonucu yok |
| LRS3-Lang+ Türkçe kısmı | Afouras, Chung & Zisserman, 2020, Interspeech | yalnız dil tanıma etiketi (TEDx) | ~57 saat | — | Türkçe dil tanıma doğruluğu %88 |

**Kapalı küme (sınıflandırma) sonuçları — WER değil**

| Çalışma | Görev | Doğruluk % | Kaynak |
|---|---|---|---|
| Topkaya & Erdoğan 2012 (HMM) | SUTAV rakam sayma | yalnız görüntü 29,12; yalnız ses 92,32; 0 dB'de ses 25,12 → ses+görüntü 41,76 | aclanthology.org/L12-1262 |
| Yargıç & Doğan 2013 (KNN, 3B dudak açıları) | 15 renk adı | 78,22 | INISTA 2013 |
| Atila & Sabaz 2022 (ResNet-18 + Bi-LSTM) | 111 kelime / 113 cümle sınıfı | 84,5 / 88,55 | JESTECH 35:101206 |
| Pourmousa & Özen 2022 (CNN) | 20 sayı | 56,25 | doi.org/10.46238/jobda.1100903 |
| Pourmousa & Özen 2024 (CNN) | sıfat / isim / fiil (19 / 33 / 19 sınıf) | 75 (özette 71,8) / 71,88 / 79,69 | IJ-AI 13(3):3250 |
| Tümer Sivri, Berkol & Erdem 2024 | Berkol verisi, 6 sınıf | CNN 76,49; LSTM 77,81; BGRU 77,81 | dergipark.org.tr/en/pub/gujs/article/1239207 |
| Pervan Akman ve ark. 2024 | 6 sınıf | CNN 60; LSTM 56 | dergipark.org.tr/en/pub/ijmsit/article/1524150 |
| Pervan Akman, Berkol & Erdem 2025 | 10 sınıf | CNN 61,44 | dergipark.org.tr/en/pub/ijmsit/article/1650231 |
| Erbey & Barışçı 2025 | rakamlar (dudak bölgesi) | CNN 67,12; LSTM 75,53; C3D 86,32; I3D 93,24; topluluk 94,53 | doi.org/10.3390/app15020563 |

Atila & Sabaz'ın %88,55'lik "cümle" sonucu 113 sabit cümleden birini seçmektir; WER ile karşılaştırılamaz.

**Bağlam: Whisper'ın Türkçe ASR hatası (etiket kalitesi için)**

| Model | Common Voice Türkçe WER | FLEURS Türkçe WER | Kaynak |
|---|---|---|---|
| Whisper medium | 17,7 (CV9) | 10,4 | Radford ve ark., arxiv.org/abs/2212.04356, Tablo 11, 13 |
| Whisper large-v2 | 14,5 (CV9) | 8,4 | aynı |
| Whisper large-v3 | 12,0 (CV15) | 6,7 | github.com/openai/whisper (dil grafiği) |

Bu sayılar okuma konuşmasında ve Whisper'ın metin normalleştirmesinden sonra ölçülmüş. Meclis yayınındaki ham
etiket hatası farklı olabilir. Etiketlerimizde de bir miktar hata olduğunu gösteriyor (bkz. §7).

### 6.8 Sonucumuzun konumu

1. **Türkçe.** Bildiğimiz kadarıyla bu, açık sözlüklü Türkçe dudak okumada WER *ve* CER raporlayan ilk ayrıntılı
   sonuç. Ayrıca Türkçe dudak okumada dil modeliyle yeniden puanlamanın ilk uygulaması.
   - Tek karşılaştırılabilir yayın MultiVSR: 100 saatle 53,5 WER, dil modelsiz.
   - Biz 207,8 saatle dil modelsiz 34,06, dil modeliyle 28,46 alıyoruz.
   - Test kümeleri, alanlar (YouTube ↔ meclis) ve test etiketleri (elle düzeltilmiş ↔ Whisper) farklı olduğu için
     doğrudan sıralama yapılamaz. Bizim test kümemiz tek alanlı ve muhtemelen daha kolay.
2. **Benzer veri miktarındaki diğer diller.** 150–420 saat etiketli veriyle doğal ortam mTEDx testlerinde WER
   42–58 (İspanyolca 45,7, İtalyanca 51,8, Portekizce 47,9, Fransızca 58,3; Yeo ve ark. 2024).
   - Vietnamca ViCocktail (269 saat): 41,3.
   - MultiVSR'ın kendi test kümelerinde (11.537 saatlik ortak model): 34–41.
   - 208 saatlik tek alanlı Türkçe modelimizin 34,06'sı bu aralığın iyi ucunda. Fark büyük ölçüde alanın dar
     olmasından kaynaklanıyor olabilir.
3. **CER.** Bizim CER/WER oranımız ~0,50 (16,93 / 34,06). Başka oranlar:
   - İspanyolca mTEDx: 0,51–0,57; İtalyanca: 0,57; Fransızca: 0,65.
   - İngilizce LRS3 (AV-HuBERT): 0,65 (18,7 / 28,7).
   Türkçe'de kelime hatalarının önemli bir kısmı kısmi (ek veya birkaç harf), bu yüzden WER, CER'e göre daha
   sert cezalandırıyor. Bu, CER'in diller arası karşılaştırmada birlikte raporlanması gerektiğini destekliyor.
4. **İngilizce başlangıç noktası.** Başlangıç modelimiz İngilizce LRS3'te dil modelsiz 20,3 WER alıyor (3.291
   saat). Auto-AVSR makalesinin 19,1'i dil modeli füzyonuyla. Türkçe'ye 208 saatle aktarıldığında 34,06.
5. **Dil modelinin katkısı.** Güçlü İngilizce sistemlerde %2–8, bizde %16,5 (val %12,5). Kontrollü İngilizce
   deneyi henüz yapılmadı (§6.4).

---

## 7. Sınırlamalar ve açık noktalar

- **Etiketler Whisper'dan.** Test referansları insan tarafından denetlenmedi. 30 ek hatası örneğinin 3'ünde
  hata referanstaydı. Whisper large-v3'ün Türkçe okuma konuşmasındaki WER'i 6,7–12,0 ([§6.7](#67-türkçe)).
  Raporlanan WER'lerin bir kısmı etiket hatasıdır.
- **Tek alan.** Tüm veri meclis konuşmaları. Webcam denemelerinde WER çok daha yüksek (E03: ~%88, 104 kelime;
  alan dışı, yüz kırpma ve ışık farkları).
- **Diller arası WER karşılaştırması sınırlı.** Türkçe sondan eklemeli; tek bir yanlış ek bütün kelimeyi hatalı
  sayıyor. Bu yüzden CER de raporlanıyor. Görece karşılaştırma için İngilizce kontrol deneyi planlandı (aynı yeniden
  puanlama İngilizce Auto-AVSR modeline, LRS3 testinde). LRS3 verisi diskte yok, erişim gerekiyor.
- **Açık deney:** en iyi soldan sağa model (Kumru-2B) ile ModernBERT'in birleşimi val'de henüz denenmedi
  (tahmini ek süre ~0,25 s / klip).
- Noktalama, sayıların rakamla yazılması ve yazım düzelticinin canlı demoya bağlanması henüz yapılmadı.

---

## 8. Dosyalar ve tekrar üretim

Deney kodu `exp/decoder_tr/` altında, yerel ve git dışında (`.gitignore` içinde `/exp/`). Ana dosyalar:

| Dosya | İş |
|---|---|
| `nbest.py`, `run_b40*.sh` | beam 40 çözümleme, aday listeleri ve dec/CTC puanları |
| `orthography.py` | etiket biçimi → yazılı Türkçe (kesmeli ekler, büyük/küçük harf) |
| `lmscorer.py`, `lm_score.py` | herhangi bir Hugging Face dil modeliyle cümle puanı (causal, sağdan sola, seq2seq, PLL; 4-bit, CPU taşırma) |
| `screen.py` | minimal çift taraması (TurBLiMP + VSR çiftleri) |
| `rescore.py`, `cv.py`, `rerank.py` | ağırlık ayarı (val), test değerlendirmesi, bootstrap |
| `analyze.py`, `final_eval.py` | hata sınıflaması, yazım-adil WER |
| `bench.py` | boşta GPU hız ölçümü |
| `explog.py`, `results/experiments.jsonl`, `EXPERIMENTS.md` | deney kaydı |
| `results/rescore/F4_test_predictions.json` | önerilen sistemin test çıktıları |
| `lm_survey.md` | açık Türkçe dil modelleri listesi (model kartlarından) |
