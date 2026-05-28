import zipfile
import xml.etree.ElementTree as ET
import os

docx_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'problem', 'A题讲义.docx'))
z = zipfile.ZipFile(docx_path)
xml_content = z.read('word/document.xml')
root = ET.fromstring(xml_content)

texts = []
for elem in root.iter():
    if elem.tag.endswith('}t') and elem.text:
        texts.append(elem.text)

with open(r'e:\MCM\docx_content.txt', 'w', encoding='utf-8') as f:
    f.write(''.join(texts))
