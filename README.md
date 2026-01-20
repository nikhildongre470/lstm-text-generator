# 🎭 LSTM Text Generator

Generate Shakespearean text using LSTM Neural Networks with TensorFlow.

---

## ⚡ Quick Start

```bash
# 1. Clone repository
git clone https://github.com/nikhildongre470/lstm-text-generator.git
cd lstm-text-generator

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python main.py
```

---

## 📁 Folder Structure

```
lstm-text-generator/
├── main.py              ← Run this!
├── src/                 ← Source code
│   ├── preprocessing/   ← Data cleaning
│   ├── model/          ← LSTM architecture
│   ├── training/       ← Training logic
│   └── generation/     ← Text generation
├── requirements.txt    ← Dependencies
└── .gitignore
```

---

## 📋 Requirements

- Python 3.8+
- TensorFlow 2.x
- NumPy

Install all:
```bash
pip install -r requirements.txt
```

---

## 🎯 Usage

### Generate Text
```bash
python main.py --seed "to be or not to be" --length 200
```

### Train Model
```bash
python main.py --train --epochs 20
```

### Adjust Randomness (0.5 = less random, 1.5 = more random)
```bash
python main.py --temperature 0.7
```

---

## 🧠 How It Works

1. **Load Data** → Download Shakespeare text
2. **Preprocess** → Clean and tokenize
3. **Train Model** → Teach LSTM to predict next character
4. **Generate** → Create new Shakespearean text

The LSTM model learns character patterns and predicts what comes next.

---

## ⚙️ Configuration

Edit `main.py`:

```python
EPOCHS = 20            # Training iterations
BATCH_SIZE = 128       # Samples per update
SEQ_LENGTH = 50        # Input sequence length
TEMPERATURE = 0.7      # Randomness in output
```

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| Out of Memory | `BATCH_SIZE = 64` |
| Training Too Slow | Install GPU: `pip install tensorflow[and-cuda]` |
| Poor Text Quality | Increase `EPOCHS = 50` |
| Download Failed | Download manually from [Project Gutenberg](https://www.gutenberg.org/cache/epub/100/pg100.txt) |

---

## 📊 Expected Output

**Input:** `"to be or not to be"`

**Generated Output:**
```
to be or not to be, that is the question;
whether 'tis nobler in the mind to suffer
the slings and arrows of outrageous fortune...
```

---

## 🎓 What You Learn

✅ Text preprocessing and tokenization  
✅ LSTM neural networks  
✅ Deep learning with TensorFlow  
✅ Text generation techniques  

---

## 📚 Dataset

Shakespeare Complete Works from [Project Gutenberg](https://www.gutenberg.org/)
- Size: ~5.5 MB
- ~5 million characters

---

## 📞 Support

1. Check Troubleshooting section above
2. Read error message carefully
3. Search on Google
4. Check [TensorFlow docs](https://www.tensorflow.org/)

---

## 📄 License

MIT License

---

## ⭐ If Helpful

- Star this repository
- Share with friends

---

**Created by:** Nikhil Dongre

```bash
python main.py  # Let's go! 🚀
```
