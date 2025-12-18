"""
Script d'évaluation simplifié utilisant les données existantes
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import logging
import sys
import random

# Ajouter le dossier parent au PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.data import CatDogDataset
from src.core.model import CNNModel
from src.core.config import Config

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class SimpleModelEvaluator:
    def __init__(self, model_path, data_dir, batch_size=32, num_samples=1000):
        """
        Initialise l'évaluateur de modèle
        
        Args:
            model_path: Chemin vers le modèle sauvegardé
            data_dir: Répertoire contenant les données (PetImages)
            batch_size: Taille du batch pour l'évaluation
            num_samples: Nombre d'échantillons à évaluer
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Utilisation du device: {self.device}")
        
        # Charger le modèle
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Créer l'architecture du modèle
        config = Config()
        self.model = CNNModel(config)
        
        # Charger les poids
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model = checkpoint
        
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Modèle chargé depuis {model_path}")
        
        # Charger les données
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        full_dataset = CatDogDataset(data_dir, transform=transform)
        
        # Prendre un échantillon aléatoire
        total_size = len(full_dataset)
        if num_samples < total_size:
            indices = random.sample(range(total_size), num_samples)
            self.test_dataset = Subset(full_dataset, indices)
        else:
            self.test_dataset = full_dataset
            
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0  # Évite les problèmes de multiprocessing sur Windows
        )
        logger.info(f"Dataset de test: {len(self.test_dataset)} images")
        
        self.criterion = nn.BCEWithLogitsLoss()  # Pour classification binaire
        
    def evaluate(self):
        """
        Évalue le modèle et retourne les métriques
        
        Returns:
            dict: Dictionnaire contenant toutes les métriques
        """
        logger.info("Début de l'évaluation...")
        
        all_preds = []
        all_labels = []
        all_probs = []
        total_loss = 0.0
        
        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images).squeeze()  # Shape: (batch_size,)
                labels_float = labels.float()
                loss = self.criterion(outputs.unsqueeze(1), labels_float.unsqueeze(1))
                
                # Calculer les probabilités (sigmoid pour binaire)
                probs_dog = torch.sigmoid(outputs)  # Probabilité d'être un chien
                probs_cat = 1 - probs_dog  # Probabilité d'être un chat
                probs = torch.stack([probs_cat, probs_dog], dim=1)  # Shape: (batch_size, 2)
                
                # Prédictions (0=Chat, 1=Chien)
                predictions = (probs_dog > 0.5).long()
                
                # Stocker les résultats
                all_preds.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                total_loss += loss.item()
        
        # Convertir en numpy arrays
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Calculer les métriques
        metrics = {
            'accuracy': np.mean(all_preds == all_labels),
            'loss': total_loss / len(self.test_loader),
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs
        }
        
        logger.info(f"Évaluation terminée - Accuracy: {metrics['accuracy']:.4f}")
        return metrics
    
    def plot_confusion_matrix(self, metrics, save_path=None):
        """
        Génère et affiche la matrice de confusion
        
        Args:
            metrics: Dictionnaire de métriques
            save_path: Chemin pour sauvegarder la figure (optionnel)
        """
        cm = confusion_matrix(metrics['labels'], metrics['predictions'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Chat', 'Chien'],
            yticklabels=['Chat', 'Chien'],
            cbar_kws={'label': 'Nombre de prédictions'}
        )
        plt.title('Matrice de Confusion', fontsize=16, fontweight='bold')
        plt.ylabel('Vraie classe', fontsize=12)
        plt.xlabel('Classe prédite', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Matrice de confusion sauvegardée: {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, metrics, save_path=None):
        """
        Génère et affiche la courbe ROC
        
        Args:
            metrics: Dictionnaire de métriques
            save_path: Chemin pour sauvegarder la figure (optionnel)
        """
        # Probabilités pour la classe "Chien" (classe 1)
        dog_probs = metrics['probabilities'][:, 1]
        
        # Calculer la courbe ROC
        fpr, tpr, thresholds = roc_curve(metrics['labels'], dog_probs)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Taux de Faux Positifs', fontsize=12)
        plt.ylabel('Taux de Vrais Positifs', fontsize=12)
        plt.title('Courbe ROC (Receiver Operating Characteristic)', 
                 fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Courbe ROC sauvegardée: {save_path}")
        
        plt.show()
    
    def print_classification_report(self, metrics):
        """
        Affiche le rapport de classification détaillé
        
        Args:
            metrics: Dictionnaire de métriques
        """
        logger.info("\n" + "="*60)
        logger.info("RAPPORT DE CLASSIFICATION DÉTAILLÉ")
        logger.info("="*60)
        
        report = classification_report(
            metrics['labels'],
            metrics['predictions'],
            target_names=['Chat', 'Chien'],
            digits=4
        )
        
        print("\n" + report)
        
        # Statistiques additionnelles
        logger.info("\n" + "="*60)
        logger.info("STATISTIQUES ADDITIONNELLES")
        logger.info("="*60)
        logger.info(f"Accuracy globale: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        logger.info(f"Loss moyenne: {metrics['loss']:.4f}")
        logger.info(f"Nombre total d'images testées: {len(metrics['labels'])}")
        
        # Prédictions par classe
        for class_idx, class_name in enumerate(['Chat', 'Chien']):
            mask = metrics['labels'] == class_idx
            class_accuracy = np.mean(metrics['predictions'][mask] == class_idx)
            num_samples = np.sum(mask)
            logger.info(f"{class_name}: {class_accuracy:.4f} ({class_accuracy*100:.2f}%) - {num_samples} images")
    
    def plot_probability_distribution(self, metrics, save_path=None):
        """
        Visualise la distribution des probabilités de prédiction
        
        Args:
            metrics: Dictionnaire de métriques
            save_path: Chemin pour sauvegarder la figure (optionnel)
        """
        # Récupérer les probabilités max pour chaque prédiction
        max_probs = np.max(metrics['probabilities'], axis=1)
        
        # Séparer les prédictions correctes et incorrectes
        correct_mask = metrics['predictions'] == metrics['labels']
        correct_probs = max_probs[correct_mask]
        incorrect_probs = max_probs[~correct_mask]
        
        plt.figure(figsize=(10, 6))
        
        # Histogrammes
        plt.hist(correct_probs, bins=30, alpha=0.7, label='Prédictions correctes', 
                color='green', edgecolor='black')
        plt.hist(incorrect_probs, bins=30, alpha=0.7, label='Prédictions incorrectes', 
                color='red', edgecolor='black')
        
        plt.xlabel('Probabilité de prédiction', fontsize=12)
        plt.ylabel('Fréquence', fontsize=12)
        plt.title('Distribution des Probabilités de Prédiction', 
                 fontsize=16, fontweight='bold')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Distribution des probabilités sauvegardée: {save_path}")
        
        plt.show()


def main():
    """Point d'entrée principal"""
    # Chemins
    project_root = Path(__file__).parent.parent
    model_path = project_root / 'models' / 'cats_vs_dogs_best.pth'
    data_dir = project_root / 'data' / 'raw' / 'PetImages'
    results_dir = project_root / 'results'
    results_dir.mkdir(exist_ok=True)
    
    # Vérifier que le modèle existe
    if not model_path.exists():
        logger.error(f"Modèle non trouvé: {model_path}")
        return
    
    # Vérifier que les données existent
    if not data_dir.exists():
        logger.error(f"Données non trouvées dans {data_dir}")
        return
    
    # Créer l'évaluateur
    logger.info("🚀 Démarrage de l'évaluation du modèle...")
    evaluator = SimpleModelEvaluator(
        model_path=model_path,
        data_dir=data_dir,
        batch_size=64,
        num_samples=1000  # Évalue sur 1000 images aléatoires
    )
    
    # Évaluer le modèle
    metrics = evaluator.evaluate()
    
    # Afficher le rapport de classification
    evaluator.print_classification_report(metrics)
    
    # Générer les visualisations
    logger.info("\n📊 Génération des visualisations...")
    
    # Matrice de confusion
    evaluator.plot_confusion_matrix(
        metrics,
        save_path=results_dir / 'confusion_matrix.png'
    )
    
    # Courbe ROC
    evaluator.plot_roc_curve(
        metrics,
        save_path=results_dir / 'roc_curve.png'
    )
    
    # Distribution des probabilités
    evaluator.plot_probability_distribution(
        metrics,
        save_path=results_dir / 'probability_distribution.png'
    )
    
    logger.info("\n✅ Évaluation terminée avec succès !")
    logger.info(f"📂 Résultats sauvegardés dans: {results_dir}")


if __name__ == '__main__':
    main()
