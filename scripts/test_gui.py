"""
Interface Tkinter pour tester le modèle CNN Cats vs Dogs
"""
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
import torchvision.transforms as transforms
import logging
from pathlib import Path
import sys

# Ajouter le dossier parent au PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.model import CNNModel
from src.core.config import Config

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CatDogClassifierGUI:
    def __init__(self, root, model_path):
        self.root = root
        self.root.title("🐱🐶 Classification Chats vs Chiens")
        self.root.geometry("800x700")
        self.root.configure(bg='#2b2b2b')
        
        # Charger le modèle
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Utilisation du device: {self.device}")
        
        try:
            # Charger le checkpoint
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
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible de charger le modèle:\n{e}")
            logger.error(f"Erreur de chargement: {e}")
            root.destroy()
            return
        
        # Transformation pour les images
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.setup_ui()
        
    def setup_ui(self):
        """Configure l'interface utilisateur"""
        # Style
        title_font = ('Segoe UI', 24, 'bold')
        label_font = ('Segoe UI', 14)
        result_font = ('Segoe UI', 18, 'bold')
        
        # Titre
        title = tk.Label(
            self.root, 
            text="🐱🐶 Classificateur Chats vs Chiens",
            font=title_font,
            bg='#2b2b2b',
            fg='#ffffff'
        )
        title.pack(pady=20)
        
        # Frame pour l'image
        self.image_frame = tk.Frame(self.root, bg='#3c3c3c', relief=tk.RIDGE, bd=2)
        self.image_frame.pack(pady=10, padx=20)
        
        # Label pour l'image
        self.image_label = tk.Label(
            self.image_frame, 
            text="Aucune image chargée",
            font=label_font,
            bg='#3c3c3c',
            fg='#aaaaaa',
            width=60,
            height=20
        )
        self.image_label.pack(padx=10, pady=10)
        
        # Bouton pour charger une image
        self.load_button = tk.Button(
            self.root,
            text="📁 Charger une image",
            font=label_font,
            bg='#4a90e2',
            fg='white',
            activebackground='#357abd',
            activeforeground='white',
            command=self.load_image,
            relief=tk.FLAT,
            padx=30,
            pady=15,
            cursor='hand2'
        )
        self.load_button.pack(pady=10)
        
        # Frame pour les résultats
        self.result_frame = tk.Frame(self.root, bg='#2b2b2b')
        self.result_frame.pack(pady=20)
        
        # Label pour la prédiction
        self.prediction_label = tk.Label(
            self.result_frame,
            text="",
            font=result_font,
            bg='#2b2b2b',
            fg='#4a90e2'
        )
        self.prediction_label.pack()
        
        # Frame pour les probabilités
        self.prob_frame = tk.Frame(self.root, bg='#2b2b2b')
        self.prob_frame.pack(pady=10)
        
        # Labels pour les probabilités
        self.dog_prob_label = tk.Label(
            self.prob_frame,
            text="",
            font=label_font,
            bg='#2b2b2b',
            fg='#ffffff'
        )
        self.dog_prob_label.pack()
        
        self.cat_prob_label = tk.Label(
            self.prob_frame,
            text="",
            font=label_font,
            bg='#2b2b2b',
            fg='#ffffff'
        )
        self.cat_prob_label.pack()
        
        # Bouton pour analyser
        self.analyze_button = tk.Button(
            self.root,
            text="🔍 Analyser l'image",
            font=label_font,
            bg='#50c878',
            fg='white',
            activebackground='#3da35d',
            activeforeground='white',
            command=self.predict,
            relief=tk.FLAT,
            padx=30,
            pady=15,
            cursor='hand2',
            state=tk.DISABLED
        )
        self.analyze_button.pack(pady=10)
        
        # Info GPU
        device_info = f"Device: {self.device.type.upper()}"
        if self.device.type == 'cuda':
            device_info += f" - {torch.cuda.get_device_name(0)}"
        
        info_label = tk.Label(
            self.root,
            text=device_info,
            font=('Segoe UI', 10),
            bg='#2b2b2b',
            fg='#888888'
        )
        info_label.pack(side=tk.BOTTOM, pady=10)
        
    def load_image(self):
        """Charge une image depuis le système de fichiers"""
        file_path = filedialog.askopenfilename(
            title="Sélectionner une image",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp *.gif"),
                ("Tous les fichiers", "*.*")
            ]
        )
        
        if file_path:
            try:
                # Charger et afficher l'image
                self.current_image_path = file_path
                image = Image.open(file_path)
                
                # Redimensionner pour l'affichage
                display_size = (400, 400)
                image.thumbnail(display_size, Image.Resampling.LANCZOS)
                
                # Convertir pour Tkinter
                photo = ImageTk.PhotoImage(image)
                
                # Afficher l'image
                self.image_label.configure(image=photo, text="")
                self.image_label.image = photo  # Garder une référence
                
                # Activer le bouton d'analyse
                self.analyze_button.config(state=tk.NORMAL)
                
                # Réinitialiser les résultats
                self.prediction_label.config(text="")
                self.dog_prob_label.config(text="")
                self.cat_prob_label.config(text="")
                
                logger.info(f"Image chargée: {file_path}")
                
            except Exception as e:
                messagebox.showerror("Erreur", f"Impossible de charger l'image:\n{e}")
                logger.error(f"Erreur lors du chargement: {e}")
    
    def predict(self):
        """Prédit la classe de l'image chargée"""
        if not hasattr(self, 'current_image_path'):
            return
        
        try:
            # Charger et transformer l'image
            image = Image.open(self.current_image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Prédiction
            with torch.no_grad():
                output = self.model(image_tensor).squeeze()  # Single logit
                
                # Probabilités (sigmoid pour binaire)
                dog_prob_raw = torch.sigmoid(output).item()
                cat_prob_raw = 1 - dog_prob_raw
                
                # Prédiction (0=Chat, 1=Chien)
                predicted_class = 1 if dog_prob_raw > 0.5 else 0
                
            # Classes: 0 = Chat, 1 = Chien
            class_names = ['Chat 🐱', 'Chien 🐶']
            predicted_label = class_names[predicted_class]
            confidence = dog_prob_raw * 100 if predicted_class == 1 else cat_prob_raw * 100
            
            # Probabilités individuelles
            cat_prob = cat_prob_raw * 100
            dog_prob = dog_prob_raw * 100
            
            # Afficher les résultats
            self.prediction_label.config(
                text=f"Prédiction: {predicted_label} ({confidence:.1f}%)"
            )
            
            # Barres de probabilité avec émojis et couleurs
            self.cat_prob_label.config(
                text=f"🐱 Chat:  {'█' * int(cat_prob/5)} {cat_prob:.1f}%",
                fg='#ff6b9d' if predicted_class == 0 else '#888888'
            )
            
            self.dog_prob_label.config(
                text=f"🐶 Chien: {'█' * int(dog_prob/5)} {dog_prob:.1f}%",
                fg='#4a90e2' if predicted_class == 1 else '#888888'
            )
            
            logger.info(f"Prédiction: {predicted_label} ({confidence:.1f}%)")
            
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur lors de la prédiction:\n{e}")
            logger.error(f"Erreur de prédiction: {e}")


def main():
    """Point d'entrée principal"""
    # Chemin du modèle
    project_root = Path(__file__).parent.parent
    model_path = project_root / 'models' / 'cats_vs_dogs_best.pth'
    
    if not model_path.exists():
        print(f"❌ Erreur: Modèle non trouvé à {model_path}")
        print("Assurez-vous que le modèle est entraîné et sauvegardé.")
        return
    
    # Créer l'interface
    root = tk.Tk()
    app = CatDogClassifierGUI(root, model_path)
    root.mainloop()


if __name__ == '__main__':
    main()
