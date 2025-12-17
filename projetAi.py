import sys
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import numpy as np
from sklearn import tree
import matplotlib.pyplot as plt

class ArbreDecision:
    """Classe pour générer et afficher l'arbre de décision sklearn"""
    def __init__(self):
        self.clf = self.entrainer_modele()
        
    def entrainer_modele(self):
        """Entraîne le modèle d'arbre de décision"""
        # Données d'apprentissage : symptômes -> diagnostic
        # Chaque ligne : [Fièvre, Toux, Mal_de_tête, Fatigue]
        X = [
            [1, 1, 1, 1],  # Grippe sévère
            [1, 1, 1, 0],  # Grippe modérée
            [1, 0, 1, 1],  # Fièvre avec fatigue
            [1, 0, 0, 1],  # État fébrile
            [0, 1, 0, 1],  # Rhume avec fatigue
            [0, 1, 0, 0],  # Rhume simple
            [0, 0, 1, 0],  # Céphalée seule
            [0, 0, 0, 1],  # Fatigue seule
        ]
        
        Y = [
            "Grippe sévère",
            "Grippe modérée",
            "Infection virale",
            "État fébrile",
            "Rhume + Fatigue",
            "Rhume simple",
            "Céphalée",
            "Fatigue chronique"
        ]
        
        # Création et entraînement de l'arbre
        clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=3)
        clf = clf.fit(X, Y)
        return clf
    
    def diagnostiquer(self, symptomes):
        """Retourne le diagnostic basé sur les symptômes"""
        # Créer le vecteur d'entrée [Fièvre, Toux, Mal de tête, Fatigue]
        vecteur = [0, 0, 0, 0]
        
        for symptome in symptomes:
            if symptome in ['Fièvre', 'Frissons']:
                vecteur[0] = 1  # Fièvre
            elif symptome == 'Toux':
                vecteur[1] = 1  # Toux
            elif symptome == 'Mal de tête':
                vecteur[2] = 1  # Mal de tête
            elif symptome == 'Fatigue':
                vecteur[3] = 1  # Fatigue
            elif symptome in ['Douleurs musculaires', 'Nausées']:
                vecteur[0] = 1  # Considéré comme grippal
        
        # Faire la prédiction
        data = np.array([vecteur])
        prediction = self.clf.predict(data)
        
        return prediction[0]
    
    def visualiser_arbre_matplotlib(self):
        """Affiche l'arbre de décision avec matplotlib"""
        plt.figure(figsize=(14, 10), facecolor='#F8F4FF')
        
        feature_names = ["Fièvre", "Toux", "Mal de tête", "Fatigue"]
        class_names = [
            "Grippe sévère",
            "Grippe modérée",
            "Infection virale",
            "État fébrile",
            "Rhume + Fatigue",
            "Rhume simple",
            "Céphalée",
            "Fatigue chronique"
        ]
        
        tree.plot_tree(self.clf,
                      feature_names=feature_names,
                      class_names=class_names,
                      filled=True,
                      rounded=True,
                      fontsize=10)
        
        plt.title("Arbre de décision - Diagnostic Médical", 
                  fontsize=16, 
                  color='#8B5FBD', 
                  pad=20)
        plt.tight_layout()
        plt.show()

class SymptomButton(QPushButton):
    """Bouton personnalisé pour les symptômes"""
    def __init__(self, text):
        super().__init__(text)
        self.selected = False
        self.setText(text)
        self.setCheckable(False)
        self.setCursor(Qt.PointingHandCursor)
        self.update_style()
    
    def toggle_selection(self):
        self.selected = not self.selected
        self.update_style()
    
    def update_style(self):
        if self.selected:
            self.setStyleSheet("""
                QPushButton {
                    background-color: #9B7FC9;
                    color: white;
                    border: 2px solid #8B5FBD;
                    border-radius: 10px;
                    padding: 12px;
                    font-weight: bold;
                    font-size: 12px;
                    min-width: 120px;
                    min-height: 40px;
                }
                QPushButton:hover {
                    background-color: #8B5FBD;
                }
            """)
        else:
            self.setStyleSheet("""
                QPushButton {
                    background-color: #D4C4E8;
                    color: #5D4A7A;
                    border: 2px solid #C9B4E3;
                    border-radius: 10px;
                    padding: 12px;
                    font-size: 12px;
                    min-width: 120px;
                    min-height: 40px;
                }
                QPushButton:hover {
                    background-color: #C9B4E3;
                    border: 2px solid #8B5FBD;
                }
            """)

class AppDiagnostic(QMainWindow):
    def __init__(self):
        super().__init__()
        self.symptomes_selectionnes = []
        self.symptom_buttons = {}
        self.arbre_decision = ArbreDecision()
        self.init_ui()
        
    def init_ui(self):
        # Configuration de la fenêtre
        self.setWindowTitle("Diagnostic Médical")
        self.setGeometry(100, 100, 1100, 700)
        
        # Créer le widget central
        central_widget = QWidget()
        central_widget.setStyleSheet("background-color: #F8F4FF;")
        self.setCentralWidget(central_widget)
        
        # Layout principal
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # Header avec dégradé
        header_frame = QFrame()
        header_frame.setStyleSheet("""
            QFrame {
                background-color: #8B5FBD;
                border: none;
            }
        """)
        header_frame.setFixedHeight(120)
        
        header_layout = QVBoxLayout(header_frame)
        header_layout.setContentsMargins(20, 20, 20, 20)
        
        title_label = QLabel("DIAGNOSTIC MÉDICAL")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("""
            QLabel {
                font-size: 24px;
                font-weight: bold;
                color: white;
                font-family: 'Segoe UI';
                padding: 5px;
            }
        """)
        
        sub_label = QLabel("Analyse intelligente basée sur vos symptômes")
        sub_label.setAlignment(Qt.AlignCenter)
        sub_label.setStyleSheet("""
            QLabel {
                font-size: 13px;
                color: #E6E6FA;
                font-family: 'Segoe UI';
                padding: 5px;
            }
        """)
        
        header_layout.addWidget(title_label)
        header_layout.addWidget(sub_label)
        
        main_layout.addWidget(header_frame)
        
        # Contenu principal
        content_widget = QWidget()
        content_widget.setStyleSheet("background-color: #F8F4FF;")
        content_layout = QHBoxLayout(content_widget)
        content_layout.setSpacing(20)
        content_layout.setContentsMargins(20, 20, 20, 20)
        
        # Colonne gauche - Sélection des symptômes
        left_column = QWidget()
        left_column.setMaximumWidth(450)
        left_layout = QVBoxLayout(left_column)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        # Frame de sélection
        selection_group = QGroupBox("CARACTÉRISTIQUES")
        selection_group.setStyleSheet("""
            QGroupBox {
                font-size: 16px;
                font-weight: bold;
                color: #8B5FBD;
                font-family: 'Segoe UI';
                border: 2px solid #C9B4E3;
                border-radius: 10px;
                margin-top: 10px;
                padding-top: 20px;
                background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 0 10px 0 10px;
                color: #8B5FBD;
            }
        """)
        
        selection_layout = QVBoxLayout()
        selection_layout.setContentsMargins(15, 15, 15, 15)
        
        # Grille pour les boutons de symptômes
        symptomes_liste = [
            "Fièvre", "Toux", "Mal de tête", "Fatigue",
            "Douleurs musculaires", "Éternuements", "Mal de gorge",
            "Écoulement nasal", "Nausées", "Diarrhée",
            "Frissons", "Perte d'appétit"
        ]
        
        grid_layout = QGridLayout()
        grid_layout.setSpacing(10)
        grid_layout.setContentsMargins(5, 5, 5, 5)
        
        row, col = 0, 0
        for i, symptome in enumerate(symptomes_liste):
            btn = SymptomButton(symptome)
            btn.clicked.connect(self.create_toggle_handler(btn, symptome))
            self.symptom_buttons[symptome] = btn
            grid_layout.addWidget(btn, row, col)
            
            col += 1
            if col > 1:  # 2 colonnes
                col = 0
                row += 1
        
        selection_layout.addLayout(grid_layout)
        selection_layout.addSpacing(20)
        
        # Boutons de contrôle
        control_layout = QHBoxLayout()
        control_layout.setSpacing(10)
        
        self.analyze_btn = QPushButton("ANALYSER")
        self.analyze_btn.setStyleSheet("""
            QPushButton {
                background-color: #9B7FC9;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 15px;
                font-weight: bold;
                font-size: 14px;
                font-family: 'Segoe UI';
            }
            QPushButton:hover {
                background-color: #8B5FBD;
            }
            QPushButton:pressed {
                background-color: #7A4FA3;
            }
        """)
        self.analyze_btn.setCursor(Qt.PointingHandCursor)
        self.analyze_btn.clicked.connect(self.generer_diagnostic)
        
        reset_btn = QPushButton("RÉINITIALISER")
        reset_btn.setStyleSheet("""
            QPushButton {
                background-color: #D4C4E8;
                color: #8B5FBD;
                border: none;
                border-radius: 8px;
                padding: 15px;
                font-weight: bold;
                font-size: 14px;
                font-family: 'Segoe UI';
                min-width: 60px;
            }
            QPushButton:hover {
                background-color: #C9B4E3;
            }
            QPushButton:pressed {
                background-color: #BDA8D8;
            }
        """)
        reset_btn.setCursor(Qt.PointingHandCursor)
        reset_btn.clicked.connect(self.reinitialiser)
        
        control_layout.addWidget(self.analyze_btn)
        control_layout.addWidget(reset_btn)
        
        selection_layout.addLayout(control_layout)
        selection_group.setLayout(selection_layout)
        
        left_layout.addWidget(selection_group)
        
        # Colonne droite - Résultats
        right_column = QWidget()
        right_layout = QVBoxLayout(right_column)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        # Frame de résultat
        result_group = QGroupBox("RÉSULTAT DU DIAGNOSTIC")
        result_group.setStyleSheet("""
            QGroupBox {
                font-size: 16px;
                font-weight: bold;
                color: #8B5FBD;
                font-family: 'Segoe UI';
                border: 2px solid #C9B4E3;
                border-radius: 10px;
                margin-top: 10px;
                padding-top: 20px;
                background-color: #F0E6FF;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 0 10px 0 10px;
                color: #8B5FBD;
            }
        """)
        
        result_layout = QVBoxLayout()
        result_layout.setContentsMargins(20, 20, 20, 20)
        
        self.result_label = QLabel("Sélectionnez des symptômes et cliquez sur ANALYSER")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("""
            QLabel {
                font-size: 14px;
                color: #5D4A7A;
                font-family: 'Segoe UI';
                padding: 30px;
                background-color: rgba(255, 255, 255, 0.7);
                border-radius: 10px;
                border: 2px dashed #C9B4E3;
                min-height: 120px;
            }
        """)
        self.result_label.setWordWrap(True)
        
        result_layout.addWidget(self.result_label)
        result_layout.addSpacing(20)
        
        # Bouton pour visualiser l'arbre
        tree_btn = QPushButton("Visualiser l'arbre de décision")
        tree_btn.setStyleSheet("""
            QPushButton {
                background-color: #D4C4E8;
                color: #5D4A7A;
                border: none;
                border-radius: 8px;
                padding: 12px;
                font-size: 14px;
                font-family: 'Segoe UI';
            }
            QPushButton:hover {
                background-color: #C9B4E3;
            }
            QPushButton:pressed {
                background-color: #BDA8D8;
            }
        """)
        tree_btn.setCursor(Qt.PointingHandCursor)
        tree_btn.clicked.connect(self.visualiser_arbre)
        
        result_layout.addWidget(tree_btn)
        result_group.setLayout(result_layout)
        
        right_layout.addWidget(result_group)
        
        # Ajout des colonnes
        content_layout.addWidget(left_column)
        content_layout.addWidget(right_column)
        
        main_layout.addWidget(content_widget, 1)
        
        # Footer
        footer = QLabel("© 2024 Diagnostic Médical - Système d'aide au diagnostic")
        footer.setAlignment(Qt.AlignCenter)
        footer.setStyleSheet("""
            QLabel {
                font-size: 10px;
                color: #9B7FC9;
                font-family: 'Segoe UI';
                padding: 15px;
                background-color: #F8F4FF;
                border-top: 1px solid #E6E6FA;
            }
        """)
        main_layout.addWidget(footer)
        
        # Force le rafraîchissement de l'interface
        central_widget.update()
        
    def create_toggle_handler(self, button, symptome):
        """Crée un gestionnaire de clic pour un bouton de symptôme"""
        def handler():
            self.toggle_symptome(button, symptome)
        return handler
        
    def toggle_symptome(self, button, symptome):
        """Active/désactive un symptôme"""
        button.toggle_selection()
        
        if button.selected:
            if symptome not in self.symptomes_selectionnes:
                self.symptomes_selectionnes.append(symptome)
        else:
            if symptome in self.symptomes_selectionnes:
                self.symptomes_selectionnes.remove(symptome)
        
        # Afficher le nombre de symptômes sélectionnés
        self.result_label.setText(f"{len(self.symptomes_selectionnes)} symptôme(s) sélectionné(s)\n\nCliquez sur ANALYSER pour le diagnostic")
    
    def generer_diagnostic(self):
        """Génère le diagnostic basé sur les symptômes sélectionnés"""
        if not self.symptomes_selectionnes:
            self.result_label.setText("⚠️ Sélectionnez au moins un symptôme")
            self.result_label.setStyleSheet("""
                QLabel {
                    font-size: 14px;
                    font-weight: bold;
                    color: #FF6B6B;
                    font-family: 'Segoe UI';
                    padding: 30px;
                    background-color: rgba(255, 255, 255, 0.7);
                    border-radius: 10px;
                    border: 2px dashed #FF6B6B;
                    min-height: 120px;
                }
            """)
            return
        
        # Générer le diagnostic
        try:
            diagnostic = self.arbre_decision.diagnostiquer(self.symptomes_selectionnes)
            
            # Mettre à jour l'affichage
            self.result_label.setText(f"🎯 DIAGNOSTIC:\n{diagnostic}\n\nSymptômes: {', '.join(self.symptomes_selectionnes)}")
            
            # Animation de changement de couleur
            self.animate_result()
            
        except Exception as e:
            self.result_label.setText(f"Erreur: {str(e)}")
    
    def animate_result(self):
        """Animation de changement de couleur pour le résultat"""
        self.result_label.setStyleSheet("""
            QLabel {
                font-size: 16px;
                font-weight: bold;
                color: #8B5FBD;
                font-family: 'Segoe UI';
                padding: 30px;
                background-color: rgba(255, 255, 255, 0.9);
                border-radius: 10px;
                border: 2px solid #8B5FBD;
                min-height: 120px;
            }
        """)
    
    def visualiser_arbre(self):
        """Affiche l'arbre de décision avec matplotlib"""
        try:
            self.arbre_decision.visualiser_arbre_matplotlib()
        except Exception as e:
            QMessageBox.warning(self, "Erreur", f"Impossible d'afficher l'arbre:\n{str(e)}")
    
    def reinitialiser(self):
        """Réinitialise toutes les sélections"""
        for symptome, button in self.symptom_buttons.items():
            if button.selected:
                button.toggle_selection()
        
        self.symptomes_selectionnes = []
        self.result_label.setText("Sélectionnez des symptômes et cliquez sur ANALYSER")
        self.result_label.setStyleSheet("""
            QLabel {
                font-size: 14px;
                color: #5D4A7A;
                font-family: 'Segoe UI';
                padding: 30px;
                background-color: rgba(255, 255, 255, 0.7);
                border-radius: 10px;
                border: 2px dashed #C9B4E3;
                min-height: 120px;
            }
        """)

def main():
    app = QApplication(sys.argv)
    
    # Style moderne
    app.setStyle('Fusion')
    
    # Palette de couleurs
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(248, 244, 255))
    palette.setColor(QPalette.WindowText, QColor(93, 74, 122))
    palette.setColor(QPalette.Base, QColor(255, 255, 255))
    palette.setColor(QPalette.AlternateBase, QColor(240, 230, 255))
    palette.setColor(QPalette.ToolTipBase, QColor(139, 95, 189))
    palette.setColor(QPalette.ToolTipText, QColor(255, 255, 255))
    palette.setColor(QPalette.Text, QColor(93, 74, 122))
    palette.setColor(QPalette.Button, QColor(155, 127, 201))
    palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
    palette.setColor(QPalette.BrightText, QColor(255, 255, 255))
    palette.setColor(QPalette.Link, QColor(139, 95, 189))
    palette.setColor(QPalette.Highlight, QColor(139, 95, 189))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)
    
    # Créer et afficher la fenêtre
    window = AppDiagnostic()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
