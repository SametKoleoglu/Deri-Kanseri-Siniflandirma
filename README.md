# Deri Kanseri Sınıflandırma

Bu proje, görüntü analizi kullanarak deri lezyonlarını iyi huylu (benign) veya kötü huylu (malignant) olarak sınıflandırmak için makine öğrenmesi modelleri kullanır.

## Projeye Genel Bakış

`train.py` betiği aşağıdaki adımları gerçekleştirir:
1.  `data/train` dizininden görüntüleri yükler.
2.  Görüntüleri ön işler (gri tonlamaya dönüştürme, yeniden boyutlandırma).
3.  Yönlendirilmiş Gradyanların Histogramı (HOG) yöntemini kullanarak özellik çıkarımı yapar.
4.  İki farklı sınıflandırma modeli eğitir:
    *   Lojistik Regresyon
    *   K-En Yakın Komşu (KNN)
5.  Modelleri Doğruluk (Accuracy), F1 Skoru, Hassasiyet (Precision) ve Duyarlılık (Recall) metriklerine göre değerlendirir.
6.  Model performanslarının bir karşılaştırmasını ve karışıklık matrislerini (confusion matrix) görüntüler.

## Veri Seti

Veri setinin aşağıdaki dizin yapısında olması beklenmektedir:

```
data/
├── train/
│   ├── benign/
│   │   ├── image1.jpg
│   │   └── ...
│   └── malignant/
│       ├── image1.jpg
│       └── ...
└── test/
    ├── benign/
    │   └── ...
    └── malignant/
        └── ...
```

## Kurulum

Projeyi çalıştırmak için gereken Python kütüphanelerini `requirements.txt` dosyasını kullanarak kurabilirsiniz:

```bash
pip install -r requirements.txt
```

## Kullanım

Modelleri eğitmek ve değerlendirme sonuçlarını görmek için `train.py` betiğini çalıştırın:

```bash
python train.py
```
