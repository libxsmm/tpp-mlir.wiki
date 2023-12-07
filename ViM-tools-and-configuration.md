## Basic Configuration

```vim
" Syntax highlight
filetype indent plugin on
syntax on

" Force UTF-8 encoding
set encoding=utf-8

" Visual cues
set showmode
set showcmd

" Indentation, spaces not tabs
set autoindent
set tabstop=2
set expandtab
set bs=2
set shiftwidth=2
set softtabstop=2
set tabpagemax=30

" Makefiles with tabs not spaces
autocmd FileType make setlocal noexpandtab

" Search & Replace (/ n N)
set ignorecase
set smartcase
set incsearch
set showmatch

" File search (open tab, file search) ignore pattern
set wildignore+=*/tmp/*,*.so,*.swp,*.zip,*.a,*.png,*.jpg,*.gif,*.o,.git,.svn

" Remember line position after close
if has("autocmd")
  au BufReadPost * if line("'\"") > 1 && line("'\"") <= line("$") | exe "normal! g'\"" | endif
endif

" Spell check
set spell spelllang=en_gb
set nospell

" Force-reload of current/all open buffers (safer than auto-reload)
nmap <F5> :open<CR>
nmap <C-F5> :checktime<CR>

" Terminal mode
set t_Co=256

" LLVM File types (syntax highlight)
augroup filetype
  au! BufRead,BufNewFile *.ll set filetype=llvm
  au! BufRead,BufNewFile *.td set filetype=tablegen
  au BufRead,BufNewFile *.inc set filetype=cpp
  au BufRead,BufNewFile *.def set filetype=cpp
augroup END

" 80-column colour
highlight ColorColumn ctermbg=235 guibg=#2c2d27
let &colorcolumn=81

" Move between windows with Alt+Arrows
nmap <silent> <A-Up> :wincmd k<CR>
nmap <silent> <A-Down> :wincmd j<CR>
nmap <silent> <A-Left> :wincmd h<CR>
nmap <silent> <A-Right> :wincmd l<CR>

" Move across tabs with Ctrl+Arrows
nmap <silent> <C-t> :tabnew<CR>
nmap <silent> <C-Up> :tabprev<CR>
nmap <silent> <C-Down> :tabnext<CR>

" Move across buffers with Ctrl+b
nmap <silent> <C-b> :bnext<CR>
nmap <silent> <C-S-b> :bprev<CR>
```

## Plugins

For plugins, you can use [Vundle](https://github.com/VundleVim/Vundle.vim).

Follow the [quick start](https://github.com/VundleVim/Vundle.vim#quick-start) guide.

After adding all plugins in your `~/.vimrc`, open ViM and type `:VundleInstall` to install all plugins (clone the repos inside `~/.vim/bundle`).
Later, use `:VundleUpdate` to update the plugins.
Some plugins (like YCM) need to be rebuilt by hand after update.

### NERDTree

Provides a "navigation" tab for opening files across multiple folders.

```vim
""""""""""""""""""""""""""""""" NERD Tree
Plugin 'scrooloose/nerdtree'
" CTRL+n opens/closes the tree
map <C-n> :NERDTreeToggle<CR>
" TAB opens the tree
map <C-i> :NERDTreeFind<CR>
" ENTER selects the file and closes it
let g:NERDTreeQuitOnOpen = 1
```

### CTRL+P

```vim
""""""""""""""""""""""""""""""" CTRL+P
Plugin 'kien/ctrlp.vim'
let g:ctrlp_regexp = 1
let g:ctrlp_by_filename = 1
let g:ctrlp_clear_cache_on_exit = 0
"let g:ctrlp_working_path_mode = 'ra'
let g:ctrlp_working_path_mode = 0
let g:ctrlp_show_hidden = 0
let g:ctrlp_max_files = 0
let g:ctrlp_custom_ignore = 'pycache\|build\|git'
let g:ctrlp_open_multiple_files = '2vjr'
map <C-p><C-r> :CtrlPMRUFiles<CR>
map <C-p><C-b> :CtrlPBuffer<CR>
```