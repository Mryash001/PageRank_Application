from flask import Flask, request, jsonify
from flask_cors import CORS
from pagerank import compute_pagerank
app = Flask(__name__)
CORS(app)
@app.route('/')
def home():
    return "PageRank Backend is Running!"
@app.route('/pagerank', methods=['POST'])
def pagerank():
    data = request.json
    nodes = data['nodes']
    edges = data['edges']
    result = compute_pagerank(nodes, edges)
    return jsonify(result)
@app.route('/test')
def test():
    nodes = ["A", "B", "C"]
    edges = [["A", "B"], ["B", "C"], ["C", "A"]]
    result = compute_pagerank(nodes, edges)
    return jsonify(result)
if __name__ == '__main__':
    app.run(debug=True)