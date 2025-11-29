"""
Implementação de Máquina de Boltzmann Restrita (RBM) para MNIST

Este código implementa uma RBM do zero usando NumPy e realiza experimentos
no dataset MNIST.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import time
import warnings
warnings.filterwarnings('ignore')

# CLASSE RBM


class RBM:
    """
    Restricted Boltzmann Machine implementada com Divergência Contrastiva
    
    Parâmetros:
    -----------
    n_visible : int
        Número de unidades visíveis
    n_hidden : int
        Número de unidades ocultas
    learning_rate : float
        Taxa de aprendizado
    n_epochs : int
        Número de épocas de treinamento
    batch_size : int
        Tamanho do mini-batch
    k : int
        Número de passos de Gibbs sampling no CD-k
    """
    
    def __init__(self, n_visible=784, n_hidden=500, learning_rate=0.01, 
                 n_epochs=50, batch_size=128, k=1):
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.k = k

        self.W = np.random.normal(0, 0.01, (n_visible, n_hidden))
        self.visible_bias = np.zeros(n_visible)
        self.hidden_bias = np.zeros(n_hidden)
        

        self.reconstruction_errors = []
        
    def sigmoid(self, x):
        """Função de ativação sigmoide"""
        return 1.0 / (1.0 + np.exp(-x))
    
    def sample_hidden(self, visible):
        """
        Amostra unidades ocultas dado o estado visível
        P(h_j = 1 | v) = sigmoid(b_j + sum_i(v_i * w_ij))
        """
        hidden_prob = self.sigmoid(np.dot(visible, self.W) + self.hidden_bias)
        hidden_sample = (hidden_prob > np.random.rand(*hidden_prob.shape)).astype(float)
        return hidden_prob, hidden_sample
    
    def sample_visible(self, hidden):
        """
        Amostra unidades visíveis dado o estado oculto
        P(v_i = 1 | h) = sigmoid(a_i + sum_j(w_ij * h_j))
        """
        visible_prob = self.sigmoid(np.dot(hidden, self.W.T) + self.visible_bias)
        visible_sample = (visible_prob > np.random.rand(*visible_prob.shape)).astype(float)
        return visible_prob, visible_sample
    
    def contrastive_divergence(self, visible_data):
        """
        Realiza uma atualização usando Divergência Contrastiva CD-k
        
        Fase positiva: começa com dados reais
        Fase negativa: k passos de Gibbs sampling
        """

        pos_hidden_prob, pos_hidden_sample = self.sample_hidden(visible_data)
        pos_associations = np.dot(visible_data.T, pos_hidden_prob)

        neg_visible_sample = visible_data.copy()
        for step in range(self.k):
            neg_hidden_prob, neg_hidden_sample = self.sample_hidden(neg_visible_sample)
            neg_visible_prob, neg_visible_sample = self.sample_visible(neg_hidden_sample)

        neg_hidden_prob, _ = self.sample_hidden(neg_visible_sample)
        neg_associations = np.dot(neg_visible_sample.T, neg_hidden_prob)

        batch_size = visible_data.shape[0]
        self.W += self.learning_rate * (pos_associations - neg_associations) / batch_size
        self.visible_bias += self.learning_rate * np.mean(visible_data - neg_visible_sample, axis=0)
        self.hidden_bias += self.learning_rate * np.mean(pos_hidden_prob - neg_hidden_prob, axis=0)

        error = np.mean((visible_data - neg_visible_prob) ** 2)
        return error
    
    def fit(self, X, verbose=True):
        """
        Treina a RBM usando o dataset X
        
        Parâmetros:
        -----------
        X : array-like, shape (n_samples, n_visible)
            Dados de treinamento
        verbose : bool
            Se True, imprime progresso
        """
        n_samples = X.shape[0]
        n_batches = n_samples // self.batch_size
        
        print(f"Treinando RBM: {self.n_visible}→{self.n_hidden}")
        print(f"Épocas: {self.n_epochs}, Batch size: {self.batch_size}, LR: {self.learning_rate}")
        print("-" * 60)
        
        for epoch in range(self.n_epochs):
            epoch_error = 0
            start_time = time.time()

            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]

            for batch_idx in range(n_batches):
                batch_start = batch_idx * self.batch_size
                batch_end = batch_start + self.batch_size
                batch = X_shuffled[batch_start:batch_end]
                
                error = self.contrastive_divergence(batch)
                epoch_error += error
            
            epoch_error /= n_batches
            self.reconstruction_errors.append(epoch_error)
            
            epoch_time = time.time() - start_time
            
            if verbose and (epoch + 1) % 5 == 0:
                print(f"Época {epoch+1:3d}/{self.n_epochs} | "
                      f"Erro: {epoch_error:.4f} | "
                      f"Tempo: {epoch_time:.2f}s")
        
        print("-" * 60)
        print(f"Treinamento concluído! Erro final: {epoch_error:.4f}")
        
    def transform(self, X):
        """
        Transforma dados visíveis em representação oculta
        Retorna as probabilidades (não samples)
        """
        hidden_prob, _ = self.sample_hidden(X)
        return hidden_prob
    
    def reconstruct(self, X):
        """
        Reconstrói dados visíveis através da camada oculta
        """
        hidden_prob, _ = self.sample_hidden(X)
        visible_prob, _ = self.sample_visible(hidden_prob)
        return visible_prob



def load_mnist_data():
    """Carrega e preprocessa o dataset MNIST"""
    print("Carregando MNIST...")
    
    mnist = fetch_openml('mnist_784', version=1, parser='auto')
    X = mnist.data.to_numpy() / 255.0  
    y = mnist.target.to_numpy().astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=10000, random_state=42, stratify=y
    )
    
    print(f"Treino: {X_train.shape}, Teste: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def plot_weights(rbm, n_samples=100, save_path='weights_visualization.png'):
    """Visualiza os pesos da RBM como imagens 28x28"""
    fig, axes = plt.subplots(10, 10, figsize=(12, 12))
    fig.suptitle('Features Aprendidas pela RBM', fontsize=16)
    
    for i, ax in enumerate(axes.flat):
        if i < n_samples and i < rbm.n_hidden:
            weight = rbm.W[:, i].reshape(28, 28)
            ax.imshow(weight, cmap='RdBu', interpolation='nearest')
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Figura salva: {save_path}")


def plot_reconstruction(rbm, X_test, n_examples=10, save_path='reconstruction.png'):
    """Mostra exemplos de reconstrução"""
    indices = np.random.choice(len(X_test), n_examples, replace=False)
    originals = X_test[indices]
    reconstructed = rbm.reconstruct(originals)
    
    fig, axes = plt.subplots(2, n_examples, figsize=(15, 3))
    fig.suptitle('Reconstrução de Dígitos pela RBM', fontsize=14)
    
    for i in range(n_examples):
        axes[0, i].imshow(originals[i].reshape(28, 28), cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_ylabel('Original', fontsize=12)
        
        axes[1, i].imshow(reconstructed[i].reshape(28, 28), cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_ylabel('Reconstruída', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Figura salva: {save_path}")


def plot_training_curve(rbm, save_path='training_curve.png'):
    """Plota a curva de erro de reconstrução durante treinamento"""
    plt.figure(figsize=(10, 6))
    plt.plot(rbm.reconstruction_errors, linewidth=2)
    plt.xlabel('Época', fontsize=12)
    plt.ylabel('Erro de Reconstrução (MSE)', fontsize=12)
    plt.title('Convergência do Treinamento', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Figura salva: {save_path}")


def compare_architectures(X_train, X_test, hidden_sizes=[100, 256, 500, 1000]):
    """Experimento 1: Compara diferentes números de unidades ocultas"""
    print("\n" + "="*60)
    print("EXPERIMENTO 1: Comparando Arquiteturas")
    print("="*60)
    
    results = []
    
    for n_hidden in hidden_sizes:
        print(f"\n>>> Treinando RBM com {n_hidden} unidades ocultas...")
        start = time.time()
        
        rbm = RBM(n_visible=784, n_hidden=n_hidden, learning_rate=0.01,
                  n_epochs=50, batch_size=128, k=1)
        rbm.fit(X_train, verbose=False)
        
        reconstructed = rbm.reconstruct(X_test)
        mse = np.mean((X_test - reconstructed) ** 2)
        
        total_time = time.time() - start
        time_per_epoch = total_time / 50
        
        results.append({
            'hidden': n_hidden,
            'mse': mse,
            'time_per_epoch': time_per_epoch
        })
        
        print(f"Erro de reconstrução (teste): {mse:.4f}")
        print(f"Tempo por época: {time_per_epoch:.2f}s")
    
    print("\n" + "="*60)
    print("RESULTADOS - Arquiteturas")
    print("="*60)
    print(f"{'Unidades Ocultas':<20} {'MSE':<15} {'Tempo/época (s)':<15}")
    print("-"*60)
    for r in results:
        print(f"{r['hidden']:<20} {r['mse']:<15.4f} {r['time_per_epoch']:<15.2f}")
    
    return results


def evaluate_classification(X_train, X_test, y_train, y_test, rbm):
    """Experimento 3: Avalia classificação com e sem RBM"""
    print("\n" + "="*60)
    print("EXPERIMENTO 3: Classificação Supervisionada")
    print("="*60)

    print("\nExtraindo features com RBM...")
    X_train_rbm = rbm.transform(X_train)
    X_test_rbm = rbm.transform(X_test)
    
    classifiers = {
        'Regressão Logística': LogisticRegression(max_iter=1000, random_state=42),
        'SVM Linear': SVC(kernel='linear', random_state=42),
        'SVM RBF': SVC(kernel='rbf', gamma='scale', random_state=42),
        'k-NN (k=5)': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = []
    
    for name, clf in classifiers.items():
        print(f"\n>>> {name}")
        
        print("  - Treinando com pixels brutos...")
        clf_raw = clf
        clf_raw.fit(X_train, y_train)
        y_pred_raw = clf_raw.predict(X_test)
        acc_raw = accuracy_score(y_test, y_pred_raw) * 100
        
        # Com features RBM
        print("  - Treinando com RBM features...")
        clf_rbm = type(clf)(**clf.get_params())
        clf_rbm.fit(X_train_rbm, y_train)
        y_pred_rbm = clf_rbm.predict(X_test_rbm)
        acc_rbm = accuracy_score(y_test, y_pred_rbm) * 100
        
        results.append({
            'classifier': name,
            'acc_raw': acc_raw,
            'acc_rbm': acc_rbm,
            'gain': acc_rbm - acc_raw
        })
        
        print(f"  Pixels brutos: {acc_raw:.2f}%")
        print(f"  RBM features:  {acc_rbm:.2f}%")
        print(f"  Ganho:         {acc_rbm - acc_raw:+.2f}%")
    
    print("\n" + "="*60)
    print("RESULTADOS - Classificação")
    print("="*60)
    print(f"{'Classificador':<25} {'Pixels (%)':<15} {'RBM (%)':<15} {'Ganho':<10}")
    print("-"*60)
    for r in results:
        print(f"{r['classifier']:<25} {r['acc_raw']:<15.2f} {r['acc_rbm']:<15.2f} {r['gain']:+.2f}")
    
    return results


def main():
    print("="*60)
    print("IMPLEMENTAÇÃO DE RBM PARA MNIST")
    print("Experimentos do Artigo IEEE")
    print("="*60)
    
    X_train, X_test, y_train, y_test = load_mnist_data()
    
    
    print("\n" + "="*60)
    print("TREINAMENTO PRINCIPAL - RBM com 500 unidades ocultas")
    print("="*60)
    
    rbm_main = RBM(n_visible=784, n_hidden=500, learning_rate=0.01,
                   n_epochs=50, batch_size=128, k=1)
    rbm_main.fit(X_train, verbose=True)
    
    print("\n" + "="*60)
    print("GERANDO VISUALIZAÇÕES")
    print("="*60)
    
    plot_training_curve(rbm_main, save_path='figura1_training_curve.png')
    plot_weights(rbm_main, n_samples=100, save_path='figura2_weights.png')
    plot_reconstruction(rbm_main, X_test, n_examples=10, save_path='figura3_reconstruction.png')
    
    arch_results = compare_architectures(X_train, X_test, 
                                         hidden_sizes=[100, 256, 500, 1000])
    
    class_results = evaluate_classification(X_train, X_test, y_train, y_test, rbm_main)
    
    print("\n" + "="*60)
    print("TODOS OS EXPERIMENTOS CONCLUÍDOS!")
    print("="*60)
    print("\nArquivos gerados:")
    print("  - figura1_training_curve.png")
    print("  - figura2_weights.png")
    print("  - figura3_reconstruction.png")
    print("\nVocê pode usar essas imagens no seu artigo IEEE!")


if __name__ == "__main__":
    main()