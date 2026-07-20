import os
import io
import numpy as np
import gc  
from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
from rembg import remove, new_session
from PIL import Image

app = Flask(__name__)
CORS(app)

# Inicializa a sessão com modelo de alta precisão
session = new_session("isnet-general-use")

def process_image(input_image):
    # 1. PRÉ-PROCESSAMENTO: Converte para RGBA
    img = input_image.convert("RGBA")
    
    # 2. REMOÇÃO DE FUNDO PROFISSIONAL
    # post_process_mask=True é essencial para limpar as bordas
    # do objeto, garantindo um "crop" mais justo.
    output = remove(
        img,
        session=session,
        only_mask=False,
        post_process_mask=True 
    )

    # 3. CROP AUTOMÁTICO DO PILLOW (Alpha-aware)
    # getbbox() no Pillow sabe lidar com transparência.
    # Ele vai cortar toda a transparência que sobrar nas bordas.
    bbox = output.getbbox()
    
    # Adicionamos uma pequena margem (padding) para garantir que
    # o objeto não pareça "sufocado" pela borda se o crop for muito justo.
    if bbox: 
        padding = 5  # 5 pixels de respiro
        # Garante que o padding não exceda o tamanho da imagem original
        new_bbox = (
            max(0, bbox[0] - padding),
            max(0, bbox[1] - padding),
            min(output.width, bbox[2] + padding),
            min(output.height, bbox[3] + padding)
        )
        output = output.crop(new_bbox)
        
    return output

@app.route('/remove-bg', methods=['POST'])
def remove_background():
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image"}), 400
            
        file = request.files['image']
        input_image = Image.open(io.BytesIO(file.read()))
        
        # Processa e corta as bordas sobrando
        processed_image = process_image(input_image)
        
        # 4. CANVAS 1200x1200
        canvas_size = 1200
        canvas = Image.new("RGB", (canvas_size, canvas_size), (255, 255, 255))
        
        # Aumentamos o tamanho de preenchimento para 98%
        # Com o crop funcionando, isso vai dar o zoom que você quer.
        max_dim = int(canvas_size * 0.98)
        processed_image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        
        # Centraliza o objeto no fundo branco
        offset = ((canvas_size - processed_image.width) // 2, (canvas_size - processed_image.height) // 2)
        canvas.paste(processed_image, offset, mask=processed_image)
        
        # 5. SALVAMENTO COM QUALIDADE MÁXIMA
        img_io = io.BytesIO()
        canvas.save(img_io, 'JPEG', quality=100, subsampling=0)
        img_io.seek(0)

        # Limpeza de memória
        del input_image
        del processed_image
        gc.collect() 
        
        return send_file(img_io, mimetype='image/jpeg')
        
    except Exception as e:
        print(f"Erro no servidor: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Porta 7860 para compatibilidade com Hugging Face
    app.run(host='0.0.0.0', port=7860)