import torch
from torchtext.models import ROBERTA_LARGE_ENCODER

# Загружаем энкодер
encoder = ROBERTA_LARGE_ENCODER

# Токенизация и pipeline
text_pipeline = encoder.transform()
model = encoder.get_model()

text = ["Hello world!", "This is a test."]

# Преобразуем в тензор
tokens = text_pipeline(text)
print(tokens.shape)  # (batch, seq_len)

# Прогоняем через модель
with torch.no_grad():
    out = model(tokens)

print(out.shape)  # (batch, seq_len, hidden_dim)
