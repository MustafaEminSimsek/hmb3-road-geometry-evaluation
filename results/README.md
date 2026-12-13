# HMB3 değerlendirme sonuçları

Her veri seti aynı 5.614 kaynak kareyle karşılaştırıldı. Uygunluk için Road IoU ≥ 0,90 ve Boundary IoU ≥ 0,40 koşulları birlikte uygulanır.

| Veri seti | Yalnızca Road IoU | İki eşiği geçen | Uygunsuz | Medyan Road IoU | Medyan Boundary IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| InstructPix2Pix | 4.666 | 2.279 (%40,6) | 3.335 | 0,953 | 0,364 |
| LucyRestyle | 1.393 | 60 (%1,1) | 5.554 | 0,840 | 0,124 |
| AutoMold | 3.452 | 1.246 (%22,2) | 4.368 | 0,924 | 0,263 |
| Qwen | 2.459 | 9 (%0,2) | 5.605 | 0,888 | 0,138 |
| AutoMold ADV | 2.167 | 540 (%9,6) | 5.074 | 0,868 | 0,174 |
| LucyRestyle ADV | 1.418 | 107 (%1,9) | 5.507 | 0,811 | 0,137 |
| Qwen ADV | 1.237 | 16 (%0,3) | 5.598 | 0,800 | 0,110 |

## Veri seti dosyaları

- **InstructPix2Pix** · [Kare bazında kararlar](instructpix2pix/uygunluk.csv) · [Özet](instructpix2pix/ozet.json) · [İşaretli örnekler](instructpix2pix/examples/)
- **LucyRestyle** · [Kare bazında kararlar](lucyrestyle/uygunluk.csv) · [Özet](lucyrestyle/ozet.json) · [İşaretli örnekler](lucyrestyle/examples/)
- **AutoMold** · [Kare bazında kararlar](automold/uygunluk.csv) · [Özet](automold/ozet.json) · [İşaretli örnekler](automold/examples/)
- **Qwen** · [Kare bazında kararlar](qwen/uygunluk.csv) · [Özet](qwen/ozet.json) · [İşaretli örnekler](qwen/examples/)

- **AutoMold ADV** · [Kare bazında kararlar](automold_adv/uygunluk.csv) · [Özet](automold_adv/ozet.json) · [İşaretli örnekler](automold_adv/examples/)

- **LucyRestyle ADV** · [Kare bazında kararlar](lucyrestyle_adv/uygunluk.csv) · [Özet](lucyrestyle_adv/ozet.json) · [İşaretli örnekler](lucyrestyle_adv/examples/)

- **Qwen ADV** · [Kare bazında kararlar](qwen_adv/uygunluk.csv) · [Özet](qwen_adv/ozet.json) · [İşaretli örnekler](qwen_adv/examples/)

## Karşılaştırma dosyaları

- [Yedi veri setinin kare bazında karşılaştırması](genel_karsilastirma/kare_bazinda_karsilastirma.csv)
- [Genel sayısal özet](genel_karsilastirma/ozet.json)
- [Sunum grafiği](genel_karsilastirma/sunum_sonuc_grafigi.png)
- [Önceki deneyler ve karşılaştırmalar](archive/)

Her veri setinin ilk tarama dosyaları kendi `scan/` klasöründe bulunur.
