import pdfplumber
import requests
import os

pdf_path = "lista.pdf"
output_dir = "fotos_invitados"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def download_image(url, filename):
    try:
        response = requests.get(url, stream=True, timeout=10)
        if response.status_code == 200:
            # Try to guess extension if not provided, default to .jpg
            ext = ".jpg"
            if "content-type" in response.headers:
                ctype = response.headers["content-type"]
                if "png" in ctype: ext = ".png"
                elif "jpeg" in ctype or "jpg" in ctype: ext = ".jpg"
            
            # If filename doesn't have extension, add it
            if not os.path.splitext(filename)[1]:
                filename += ext
                
            filepath = os.path.join(output_dir, filename)
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(1024):
                    f.write(chunk)
            print(f"Downloaded: {filename}")
        else:
            print(f"Failed to download {url}: Status {response.status_code}")
    except Exception as e:
        print(f"Error downloading {url}: {e}")

with pdfplumber.open(pdf_path) as pdf:
    print(f"Processing {len(pdf.pages)} pages...")
    
    for i, page in enumerate(pdf.pages):
        print(f"Processing page {i+1}...")
        
        # Get all words to find the codes
        # Assuming 'Código' is in the first column, so x values should be low
        words = page.extract_words()
        
        # Get hyperlinks
        links = page.hyperlinks
        
        for link in links:
            # Link coordinates
            l_top = link['top']
            l_bottom = link['bottom']
            l_ymid = (l_top + l_bottom) / 2
            
            url = link.get('uri')
            if not url:
                continue
            
            # Find the code on the same row
            # strict matching on vertical alignment
            matching_code = None
            
            for word in words:
                # Check if word is on the left side (Code column)
                # Adjust '50' if the column is wider, but codes are usually short and on the left.
                # Based on screenshot, Code is the first column.
                if word['x0'] > 100: 
                    continue
                
                w_top = word['top']
                w_bottom = word['bottom']
                w_ymid = (w_top + w_bottom) / 2
                
                # Check vertical overlap
                # If the midpoints are close enough
                if abs(l_ymid - w_ymid) < 5: # 5 pixel tolerance
                    matching_code = word['text']
                    break
            
            if matching_code:
                # Clean code just in case
                matching_code = matching_code.strip()
                print(f"Found code: {matching_code} with matching link")
                download_image(url, matching_code)
            else:
                print(f"Found link but no matching code on the left for y={l_ymid}")

print("Done.")
