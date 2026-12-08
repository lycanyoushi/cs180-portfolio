"""Paginate report HTML content with correctly scaled experiment grids."""
from pathlib import Path
import html
import fitz
from bs4 import BeautifulSoup
from PIL import Image as PILImage
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,KeepTogether
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parent
URL='https://musical-scone-86c87c.netlify.app/project3/'


def export():
    import matplotlib
    fonts=Path(matplotlib.get_data_path())/'fonts/ttf'
    for name,file in [('DejaVu','DejaVuSans.ttf'),('DejaVuBold','DejaVuSans-Bold.ttf'),('DejaVuItalic','DejaVuSans-Oblique.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    pdfmetrics.registerFontFamily('DejaVu',normal='DejaVu',bold='DejaVuBold',italic='DejaVuItalic',boldItalic='DejaVuBold')
    styles=getSampleStyleSheet()
    for s in styles.byName.values():s.fontName='DejaVu';s.textColor=colors.HexColor('#171816')
    styles['BodyText'].fontSize=9.5;styles['BodyText'].leading=15;styles['BodyText'].spaceAfter=9
    styles['Title'].fontName='DejaVuBold';styles['Title'].fontSize=27;styles['Title'].leading=33;styles['Title'].alignment=0
    styles['Heading1'].fontSize=18;styles['Heading1'].leading=23;styles['Heading1'].spaceBefore=22
    styles['Heading2'].fontSize=13;styles['Heading2'].leading=18;styles['Heading2'].spaceBefore=16
    styles.add(ParagraphStyle('Caption',fontName='DejaVu',fontSize=8,leading=11,textColor=colors.HexColor('#545650'),spaceAfter=15))
    styles.add(ParagraphStyle('Label',fontName='DejaVuBold',fontSize=7,leading=10,textColor=colors.HexColor('#a8411f'),spaceBefore=16))
    styles.add(ParagraphStyle('Note',parent=styles['BodyText'],backColor=colors.HexColor('#f5e9d7'),borderPadding=9,spaceBefore=12,spaceAfter=18))
    styles.add(ParagraphStyle('Equation',parent=styles['BodyText'],fontSize=11,leading=17,backColor=colors.HexColor('#ebe7de'),borderPadding=8,spaceBefore=10,spaceAfter=16))
    soup=BeautifulSoup((ROOT/'web/index.html').read_text(encoding='utf-8'),'html.parser')
    flow=[];width=A4[0]-72
    def text(tag):
        clone=BeautifulSoup(str(tag),'html.parser');outer=clone.find()
        for child in list(outer.find_all()):
            if child.name not in ['b','strong','i','em','sub','sup','a','br','code']:child.unwrap()
            elif child.name=='a':
                href=child.get('href','')
                if href.startswith('#'):child.unwrap()
                elif not href.startswith(('http:','https:')):child['href']=URL+href
        return outer.decode_contents().replace('<code>','<font face="DejaVu">').replace('</code>','</font>')
    def walk(tag):
        if not getattr(tag,'name',None):return
        cls=tag.get('class',[])
        if tag.name in ('nav','script','style') or any(c in cls for c in ['skip','button','hero-image','downloads']):return
        if tag.name=='h1':flow.append(Paragraph(html.escape(tag.get_text(' ',strip=True)),styles['Title']));return
        if tag.name in ('h2','h3'):
            flow.append(Paragraph(text(tag),styles['Heading1' if tag.name=='h2' else 'Heading2']));return
        if tag.name=='figure':
            img=tag.find('img');caption=tag.find('figcaption')
            if img:
                path=ROOT/'web'/img['src']
                with PILImage.open(path) as im:w,h=im.size
                scale=min(width/w,570/h,1. if 'distant' in cls else 100.)
                image=Image(str(path),width=w*scale,height=h*scale);image.hAlign='LEFT'
                items=[Spacer(1,8),image]
                if caption:items += [Spacer(1,5),Paragraph(text(caption),styles['Caption'])]
                flow.append(KeepTogether(items))
            return
        if tag.name=='table':
            data=[[Paragraph(html.escape(c.get_text(' ',strip=True)),styles['Caption']) for c in tr.find_all(['th','td'])] for tr in tag.find_all('tr')]
            table=Table(data,colWidths=[width/len(data[0])]*len(data[0]),repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#ebe7de')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,-1),.4,colors.HexColor('#d9d6cd')),('LEFTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7)]))
            flow.extend([Spacer(1,8),table,Spacer(1,12)]);return
        if tag.name=='p' or tag.name=='aside' or 'equation' in cls or 'architecture' in cls or 'section-label' in cls:
            style='Note' if tag.name=='aside' or 'pending' in cls else ('Equation' if 'equation' in cls or 'architecture' in cls else ('Label' if 'section-label' in cls or 'eyebrow' in cls else 'BodyText'))
            if tag.get_text(strip=True):flow.append(Paragraph(text(tag),styles[style]))
            return
        if 'two' in cls:return
        for child in tag.children:walk(child)
    walk(soup.header);walk(soup.main);walk(soup.footer)
    output=ROOT/'artifacts';output.mkdir(exist_ok=True)
    path=output/'Project3-report.pdf'
    def page(canvas,doc):
        canvas.setFont('DejaVu',6.5);canvas.setFillColor(colors.HexColor('#545650'))
        canvas.drawString(36,A4[1]-22,URL);canvas.drawRightString(A4[0]-36,22,str(doc.page))
    doc=SimpleDocTemplate(str(path),pagesize=A4,leftMargin=36,rightMargin=36,topMargin=42,bottomMargin=40,
                          title='CS180 Project 3: Fun with Flow Models',author='Ang Cheng Jun, Lucas')
    doc.build(flow,onFirstPage=page,onLaterPages=page)
    pdf=fitz.open(path)
    for i in [0,min(2,len(pdf)-1)]:pdf[i].get_pixmap().save(output/f'pdf-page-{i+1}.png')
    content=''.join(p.get_text() for p in pdf)
    assert 'Fun with' in content and 'Flow Models' in content and 'scheduler' in content
    assert len(pdf)>1
    print(f'Generated {path} ({len(pdf)} pages); text and pagination checks passed')
    return path


if __name__=='__main__':export()
