# 焊接分析工具 (Welding Analyzer)

一個基於Python的焊接質量分析工具，使用計算機視覺技術進行藍色區域識別和分析。

## 功能特性

- 🖼️ 支持上傳焊接圖像進行分析
- 🎯 自動識別藍色焊接區域
- 📊 提供詳細的分析結果
- 🖱️ 支持矩形框拖動進行區域調整
- 💾 Sample ID 管理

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

5. 查看分析結果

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
