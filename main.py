import re
from pathlib import Path

import torch
import pandas as pd
from matplotlib import pyplot as plt
from torch import nn, optim
from torch.utils.data import TensorDataset, DataLoader, random_split

script_dir = Path(__file__).resolve().parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = script_dir / "model.pth"
loss_curve_path = script_dir / "loss_curve.png"
predictions_path = script_dir / "predictions_sample.png"
max_sentence_len = 200
batch_size = 64

class LSTMModel(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, hidden_size=32, num_layers=2, output_size=2):
        super(LSTMModel, self).__init__()
        self.embedding = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
        self.lstm = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=0.5)
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Linear(hidden_size, output_size)
        self.patience = 10

    def forward(self, x):
        x = self.embedding(x)
        lstm_output, (last_hidden_state, cell_state) = self.lstm(x)
        last_hidden_state = last_hidden_state[-1]
        last_hidden_state = self.dropout(last_hidden_state)
        output = self.fc(last_hidden_state)
        return output

    def fit(self, train_loader, val_loader, epochs=50):
        optimizer = optim.Adam(self.parameters(), lr=0.0005, weight_decay=1e-5)
        loss_fn = nn.CrossEntropyLoss()
        trigger_times = 0
        best_val_loss = float('inf')

        train_losses, val_losses = [], []
        for epoch in range(epochs):
            self.train()
            epoch_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = self(batch_X)
                loss = loss_fn(outputs, batch_y)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5)
                optimizer.step()

                epoch_loss += loss.item() * batch_X.size(0)

            val_loss = self._compute_validation_loss(val_loader, loss_fn)
            if val_loss < best_val_loss:
                trigger_times = 0
                best_val_loss = val_loss
                torch.save(self.state_dict(), model_path)
            else:
                trigger_times += 1
                if trigger_times >= self.patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

            epoch_loss = epoch_loss / len(train_loader.dataset)
            train_losses.append(epoch_loss)
            val_losses.append(val_loss)
            print(f"Epoch {epoch}, Training Loss: {epoch_loss: .6f}, Val Loss: {val_loss: .6f}")

        self.load_state_dict(torch.load(model_path, map_location=device))
        _plot_loss_curve(train_losses, val_losses)

    def predict(self, test_loader):
        all_predictions = []
        all_labels = []
        self.eval()
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = self(batch_X)
                predictions = torch.argmax(outputs, dim=1)
                all_predictions.append(predictions)
                all_labels.append(batch_y)
        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)

        return all_predictions, all_labels


    def _compute_validation_loss(self, val_loader, loss_fn):
        total_loss = 0
        self.eval()
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = self(batch_X)
                loss = loss_fn(outputs, batch_y)
                total_loss += loss.item() * batch_X.size(0)
        return total_loss / len(val_loader.dataset)


def _tokenize_text(text):
    text = text.lower()
    # Replace punctuation with spaces
    text = re.sub(r"[^a-z0-9]", " ", text)
    # Split on whitespace
    tokens = text.split()
    return tokens

def _create_vocabulary(reviews):
    vocab = {"<PAD>": 0, "<UNK>": 1}
    next_index = 2
    for review in reviews:
        for word in _tokenize_text(review):
            if word not in vocab:
                vocab[word] = next_index
                next_index += 1

    return vocab

def _tokenize_reviews(reviews, vocabulary):
    all_tokens = []
    for review in reviews:
        review_tokens = []
        for word in _tokenize_text(review):
            tokenized_word = vocabulary.get(word)
            if tokenized_word is None:
                tokenized_word = vocabulary["<UNK>"]
            review_tokens.append(tokenized_word)
        #Make sequences equal size, if lower add padding index, if bigger, trim the remaining
        if len(review_tokens) < max_sentence_len:
            padding_token = [vocabulary["<PAD>"]]
            review_tokens += padding_token * (max_sentence_len - len(review_tokens))
        elif len(review_tokens) > max_sentence_len:
            review_tokens = review_tokens[:max_sentence_len]
        all_tokens.append(review_tokens)
    return all_tokens

def _plot_loss_curve(train_losses, val_losses):
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Training Loss', marker='o')
    plt.plot(val_losses, label='Validation Loss', marker='o')
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(loss_curve_path)
    plt.close()
    print(f"Saved loss curve to {loss_curve_path}")

def plot_test_predictions(y_true, y_pred, label_map):
    reverse_label_map = {v: k for k, v in label_map.items()}
    num_samples = len(y_true)

    plt.figure(figsize=(10, 2 * num_samples))

    for i in range(num_samples):
        true_label = reverse_label_map[y_true[i].item()]
        predicted_label = reverse_label_map[y_pred[i].item()]
        color = "green" if true_label == predicted_label else "red"
        plt.text(0.05, 1 - i * 0.15, f"True: {true_label}, Pred: {predicted_label}", fontsize=12, color=color)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(predictions_path)
    plt.close()
    print(f"Saved test predictions plot to {predictions_path}")

def _load_data(label_map):
    data = pd.read_csv("data/imdb.csv")
    reviews = data['review']
    sentiments = data['sentiment']
    vocabulary = _create_vocabulary(reviews)
    tokenized_reviews = _tokenize_reviews(reviews, vocabulary)

    X_tensor = torch.LongTensor(tokenized_reviews)
    y_tensor = torch.LongTensor([label_map[s] for s in sentiments])

    dataset = TensorDataset(X_tensor, y_tensor)
    train_size = int(0.7 * len(dataset))
    val_size = int(0.2 * len(dataset))
    test_size = len(dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    return train_loader, val_loader, test_loader, len(vocabulary)

def main():
    label_map = {"negative": 0, "positive": 1}
    embedding_dim = 128
    train_loader, val_loader, test_loader, vocabulary_size = _load_data(label_map)
    model = LSTMModel(embedding_dim=embedding_dim, num_embeddings=vocabulary_size)
    model.to(device)
    model.fit(train_loader, val_loader)

    predictions, labels = model.predict(test_loader)
    accuracy = (predictions == labels).float().mean()
    print(f"Test accuracy: {accuracy: .4f}")

    num_samples = 5
    plot_test_predictions(y_true=labels[:num_samples], y_pred=predictions[:num_samples], label_map=label_map)

if __name__ == '__main__':
    main()