# Stretch 6B-S1: Embedding Space Explorer Analysis

## Method

For the word-level visualization, I selected 200 GloVe words across five semantic categories: countries, sports, business, technology, and emotions. I chose these categories because they represent different types of meaning: places, activities, financial concepts, technical terms, and feelings.

I used t-SNE to reduce the 50-dimensional GloVe vectors to 2D because t-SNE is useful for showing local clusters in high-dimensional embedding spaces.

For the document-level visualization, I selected 20 BBC News articles with 4 articles from each category: politics, sport, tech, business, and entertainment. I used DistilBERT to create 768-dimensional document embeddings, then reduced them to 2D using t-SNE.

## Analysis

The GloVe word embedding plot shows clear semantic clustering. Country words are grouped together near the top of the plot, with examples like `jordan` and `france` appearing close to other country terms. Sports words form a separate cluster on the right side, with `football` and `tennis` placed near other sports-related terms. Technology words appear mostly in the lower-left area, with words like `computer` and `internet` close together. Business words such as `money` and `market` also form their own group on the left side. Emotion words such as `happy` and `angry` cluster near the center-right.

The DistilBERT document embedding plot also shows meaningful structure across BBC News categories. Sport articles cluster strongly on the upper-right side, while tech articles are grouped on the left. Politics articles appear close together in the lower-right area, and several business articles form a cluster toward the center-left. Entertainment articles are more spread out, with some appearing near the center and others lower in the plot. This suggests that the entertainment articles may cover more varied topics compared with sport or tech.

Overall, the visualizations show that embeddings capture meaningful relationships. GloVe organizes individual words based on semantic similarity, while DistilBERT organizes full articles based on topic and context. I used t-SNE because it makes local clusters easier to see, but the exact distances in the plots should not be treated as perfect because dimensionality reduction can distort some relationships.