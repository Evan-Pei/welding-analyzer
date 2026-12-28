# 焊接分析工具 (Welding Analyzer)

一個基於Python的焊接質量分析工具，使用計算機視覺技術進行藍色區域識別和分析。

## 功能特性

- 🖼️ 支持上傳焊接圖像進行分析
- 🎯 自動識別藍色焊接區域
- 📊 提供詳細的分析結果
- 🖱️ 支持矩形框拖動進行區域調整
- 💾 Sample ID 管理
- 🗂️ 支持 TIFF/TIF 图像上传、SP/T1 层别参考图面和随机模拟出图

## 技術堆疊

- **后端**: Python Flask
- **圖像處理**: OpenCV、NumPy、SciPy
- **前端**: HTML/CSS/JavaScript

## 安裝

### 環境要求
- Python 3.8 或更高版本
- pip

### 安裝依賴

```bash
pip install -r requirements.txt
```

## 使用方法

1. 運行應用程序：
```bash
python welding_analyzer.py
```

2. 在瀏覽器中打開 `http://localhost:5000`

3. 輸入 Sample ID

4. 上傳焊接圖像
5. 選擇 SP 或 T1 層別，調整兩個焊接區域後，按「建立參考圖面」保存目前圖像及區域；每個層別保存一份，新參考圖會覆蓋該層別的舊參考圖
6. 按「模擬出圖」依該層別參考圖面及保存的焊接區域生成隨機分布，或直接分析目前圖像；模擬結果僅供測試，不代表真實焊接品質
7. 查看分析結果

## 藍色區域識別標準

- **B通道 > 100**
- **色差 > 40**

## 文件結構

```
welding-analyzer/
├── welding_analyzer.py    # 主應用程序
├── requirements.txt       # 依賴管理
└── README.md             # 本文件
```

## 許可證

MIT License

## 聯絡方式

如有問題或建議，請提出Issue或Pull Request。
