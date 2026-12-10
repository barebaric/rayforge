# Cadrage de votre travail

Apprenez à utiliser la fonction de cadrage pour prévisualiser les limites de votre travail et
assurer un alignement correct avant la découpe.

## Aperçu

Le cadrage vous permet de prévisualiser les limites exactes de votre travail laser en traçant un
contour avec le laser à faible puissance ou laser éteint. Cela permet de vérifier le positionnement
et d'éviter les erreurs coûteuses.

## Quand utiliser le cadrage

- **Premiers réglages** : Vérifier le placement du matériau
- **Positionnement précis** : S'assurer que le design tient dans les limites du matériau
- **Travaux multiples** : Confirmer l'alignement avant chaque passage
- **Matériaux coûteux** : Vérifier avant de lancer les coupes

## Comment cadrer

### Méthode 1 : Contour uniquement

Tracer la limite du travail sans allumer le laser :

1. **Chargez votre design** dans Rayforge
2. **Placez le matériau** sur le lit du laser
3. **Cliquez sur le bouton Cadrer** dans la barre d'outils
4. **Observez la tête laser** tracer le rectangle de délimitation
5. **Vérifiez le positionnement** et ajustez le matériau si nécessaire

Le bouton Cadrer est un bouton divisé : la partie principale répète la dernière variante de cadrage
choisie, et la flèche ouvre un menu avec les quatre variantes. **Cadrer** trace le rectangle de
délimitation autour de la zone brûlée. **Cadrer avec overscan** trace le trajet complet de la
machine, y compris les marges d'overscan du raster à puissance nulle qui laissent à la tête la place
d'accélérer. Les quatre variantes sont aussi disponibles dans le menu **Machine**.

### Cadrage du contour

**Cadrer le contour** suit le contour convexe du design au lieu de son rectangle de délimitation :
la forme qu'une bande élastique prendrait autour de tout ce qui est coupé. Utilisez-le pour les
dessous de verre ronds, les rondelles de tronc et les chutes, où les coins du rectangle dépassent du
matériau bien avant le design lui-même. **Cadrer le contour avec overscan** applique le même contour
au trajet complet de la machine.

Le contour suit uniquement les coupes, pas les déplacements. Les parties courbes sont tracées comme
de courts segments droits qui restent juste à l'extérieur du design, de sorte que tout le design
reste toujours à l'intérieur du cadre. Les paramètres de cadrage ci-dessous s'appliquent aux quatre
variantes.

### Méthode 2 : Aperçu à faible puissance

Certaines machines prennent en charge le cadrage à faible puissance avec un faisceau visible :

1. **Activez le mode faible puissance** dans les paramètres de la machine
2. **Réglez la puissance de cadrage** (généralement 1 à 5 %)
3. **Lancez l'opération de cadrage**
4. **Observez le contour** tracé sur la surface du matériau

<!-- prettier-ignore-start -->
:::warning[Vérifiez votre machine]
Tous les lasers ne prennent pas en charge le cadrage à faible
puissance en toute sécurité. Consultez la documentation de votre machine avant d'utiliser cette
fonctionnalité.
:::
<!-- prettier-ignore-end -->

## Paramètres de cadrage

Configurez le comportement du cadrage dans les paramètres de la tête laser de votre machine :

- **Vitesse de cadrage** : La vitesse de déplacement de la tête laser pendant le cadrage. Elle est
  définie par tête laser, donc si votre machine possède plusieurs lasers, vous pouvez utiliser des
  vitesses différentes pour chacun.
- **Puissance de cadrage** : Puissance du laser pendant le cadrage (0 pour éteint, % faible pour
  trace visible). Les machines qui cadrent avec des mouvements sans faisceau, comme Ruida et Epilog,
  ignorent ce réglage.
- **Temps de pause aux coins** : Une brève pause à chaque coin du contour. Cela vous donne un
  instant pour voir exactement où se situe chaque coin — particulièrement utile à des vitesses de
  cadrage plus élevées.
- **Nombre de répétitions** : Nombre de fois que le contour est tracé. Une valeur supérieure à un
  rend le trajet plus facile à suivre visuellement.

Tous les pilotes ne peuvent pas cadrer. Les contrôleurs G-code tracent le contour avec la vitesse et
la puissance configurées. Les contrôleurs qui cadrent avec des mouvements sans faisceau, comme Ruida
et Epilog, tracent le même polygone sans allumer le laser. Les pilotes sans prise en charge du
cadrage signalent une erreur.

<!-- prettier-ignore-start -->
:::note[Cadrage contrôlé par la machine]
Certaines machines peuvent cadrer le travail même en fonctionnement hors ligne (p. ex. depuis un
fichier G-code sur une carte mémoire). Rayforge peut inclure dans le G-code les dimensions du
travail nécessaires pour cela. Voir [Dialectes G-code](../reference/gcode-dialects.md) pour les
espaces réservés disponibles.
:::
<!-- prettier-ignore-end -->

## Utilisation des résultats du cadrage

Après le cadrage, vous pouvez :

- **Ajuster la position du matériau** si nécessaire
- **Recadrer** pour vérifier la nouvelle position
- **Lancer le travail** une fois satisfait du placement

## Conseils pour un cadrage efficace

- **Marquez les coins** : Placez de petits morceaux de ruban adhésif aux coins comme repères
- **Vérifiez l'espace** : Assurez-vous d'un espace suffisant autour du design
- **Confirmez l'orientation** : Vérifiez que le matériau est orienté correctement
- **Tenez compte du trait de scie** : Rappelez-vous que les coupes seront légèrement plus larges que
  les contours

## Cadrage avec caméra

Si votre machine prend en charge la caméra, vous pouvez :

1. **Capturer une image** du placement du matériau
2. **Superposer le design** sur la vue de la caméra
3. **Ajuster la position** virtuellement avant le cadrage
4. **Cadrer pour confirmer** l'alignement physique

Voir [Intégration de la caméra](../machine/camera.md) pour plus de détails.

## Dépannage

**Le cadre ne correspond pas au design** : Vérifiez l'origine du travail et les paramètres du
système de coordonnées

**Le laser tire pendant le cadrage** : Désactivez la puissance de cadrage ou vérifiez les paramètres
de la machine

**Le cadre est trop rapide** : Réduisez la vitesse de cadrage dans les paramètres

**La tête n'atteint pas les coins** : Vérifiez que le design est dans la zone de travail de la
machine

## Consignes de sécurité

- **Ne laissez jamais la machine sans surveillance** pendant le cadrage
- **Vérifiez que le laser est éteint** lors du cadrage sans puissance
- **Gardez les mains à l'écart** du trajet de la tête laser
- **Surveillez les obstacles** pouvant interférer avec le mouvement

## Sujets connexes

- [Positionnement de la pièce](workpiece-positioning) - Guide complet de positionnement
- [Intégration de la caméra](../machine/camera.md)
- [Guide de démarrage rapide](../getting-started/quick-start.md)
